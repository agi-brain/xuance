import contextlib
import importlib.util
import os
import tempfile
import unittest
from argparse import Namespace
from unittest.mock import patch

import gymnasium
import numpy as np

from xuance import get_runner
from xuance.environment import DummyVecEnv, make_envs
from xuance.environment.single_agent_env import REGISTRY_ENV
import xuance.environment.single_agent_env.sumo as sumo_sa_mod


@contextlib.contextmanager
def _temp_workdir():
    """Run a test block in an isolated temp working directory so logs/models stay clean."""
    orig_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmpdir:
        os.chdir(tmpdir)
        try:
            yield tmpdir
        finally:
            os.chdir(orig_cwd)


class _FakeSumoEnv:
    """Deterministic stub mimicking ``sumo_rl.SumoEnvironment(single_agent=True)`` for CI tests."""

    _is_stub = True

    def __init__(
        self,
        net_file,
        route_file,
        single_agent=True,
        use_gui=False,
        begin_time=0,
        num_seconds=20,
        delta_time=5,
        yellow_time=2,
        min_green=5,
        max_green=50,
        reward_fn="diff-waiting-time",
        sumo_warnings=False,
        sumo_seed="random",
        render_mode=None,
        **kwargs,
    ):
        self.net_file = net_file
        self.route_file = route_file
        self.single_agent = single_agent
        self.use_gui = use_gui
        self.begin_time = int(begin_time)
        self.sim_max_time = self.begin_time + int(num_seconds)
        self.delta_time = int(delta_time)
        self.yellow_time = int(yellow_time)
        self.min_green = int(min_green)
        self.max_green = int(max_green)
        self.reward_fn = reward_fn
        self.sumo_warnings = sumo_warnings
        self.sumo_seed = sumo_seed
        self.render_mode = render_mode
        self.extra_kwargs = kwargs

        self.observation_space = gymnasium.spaces.Box(low=0.0, high=1.0, shape=(11,), dtype=np.float32)
        self.action_space = gymnasium.spaces.Discrete(4)
        self.sim_step = float(self.begin_time)
        self.last_actions = []
        self.close_calls = 0

    def _make_obs(self):
        t_norm = min(1.0, (self.sim_step - self.begin_time) / max(1.0, self.sim_max_time - self.begin_time))
        obs = np.full((11,), t_norm, dtype=np.float32)
        obs[0] = 1.0
        return obs

    def _make_info(self, step_idx=0):
        return {
            "step": self.sim_step,
            "system_total_stopped": max(0, 4 - step_idx % 3),
            "system_total_waiting_time": float(10.0 + step_idx * 2.5),
            "system_mean_waiting_time": float(2.0 + step_idx * 0.5),
            "system_mean_speed": float(8.5 + (step_idx % 4) * 0.5),
        }

    def reset(self, seed=None, **kwargs):
        if seed is not None:
            self.sumo_seed = seed
        self.sim_step = float(self.begin_time)
        return self._make_obs(), self._make_info(0)

    def step(self, action):
        assert isinstance(action, (int, np.integer)), f"Expected integer action, got {type(action)}"
        self.last_actions.append(int(action))
        self.sim_step += float(self.delta_time)
        step_idx = int((self.sim_step - self.begin_time) // max(1, self.delta_time))
        reward = -0.5 * float(step_idx) + 0.1 * float(action)
        terminated = False
        truncated = self.sim_step >= self.sim_max_time
        return self._make_obs(), reward, terminated, truncated, self._make_info(step_idx)

    def close(self):
        self.close_calls += 1


def _sumo_stub_config(**overrides):
    defaults = dict(
        env_name="SUMO",
        env_id="2way-single-intersection",
        env_seed=1,
        begin_time=0,
        num_seconds=20,
        delta_time=5,
        yellow_time=2,
        min_green=5,
        max_green=50,
        reward_fn="diff-waiting-time",
        use_gui=False,
        sumo_warnings=False,
        sumo_kwargs={},
        parallels=1,
        vectorize="DummyVecEnv",
        render_mode="rgb_array",
        evaluate_on_done=False,
    )
    defaults.update(overrides)
    return Namespace(**defaults)


def _has_real_sumo() -> bool:
    sumo_sa_mod._ensure_sumo_home()
    return (
        importlib.util.find_spec("sumo_rl") is not None
        and os.path.isdir(os.environ.get("SUMO_HOME", ""))
    )


class TestSUMOUnit(unittest.TestCase):
    def test_registry_contains_sumo(self):
        self.assertIn("SUMO", REGISTRY_ENV)
        self.assertIs(REGISTRY_ENV["SUMO"], sumo_sa_mod.SUMO_Env)

    def test_ensure_sumo_home_fallback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bin_dir = os.path.join(tmpdir, "bin")
            tools_dir = os.path.join(tmpdir, "tools")
            os.makedirs(bin_dir, exist_ok=True)
            os.makedirs(tools_dir, exist_ok=True)
            fake_bin = os.path.join(bin_dir, "sumo")
            with patch.dict(os.environ, {}, clear=True), patch.dict(
                "sys.modules", {"sumo": None}
            ), patch("shutil.which", return_value=fake_bin):
                resolved = sumo_sa_mod._ensure_sumo_home()
                self.assertEqual(resolved, tmpdir)
                self.assertEqual(os.environ.get("SUMO_HOME"), tmpdir)

    def test_resolve_sumo_files_presets_and_custom(self):
        net_path, route_path, begin_time, scenario_id = sumo_sa_mod._resolve_sumo_files(
            _sumo_stub_config(env_id="cologne1"), validate_paths=False
        )
        self.assertTrue(net_path.replace("\\", "/").endswith("RESCO/cologne1/cologne1.net.xml"))
        self.assertTrue(route_path.replace("\\", "/").endswith("RESCO/cologne1/cologne1.rou.xml"))
        self.assertEqual(begin_time, 25200)
        self.assertEqual(scenario_id, "cologne1")

        with self.assertRaises(ValueError):
            sumo_sa_mod._resolve_sumo_files(_sumo_stub_config(env_id="nonexistent-map"), validate_paths=False)

        with self.assertRaises(ValueError):
            sumo_sa_mod._resolve_sumo_files(_sumo_stub_config(net_file="only_net.net.xml"), validate_paths=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            nf = os.path.join(tmpdir, "custom.net.xml")
            rf = os.path.join(tmpdir, "custom.rou.xml")
            with open(nf, "w", encoding="utf-8") as f:
                f.write("<net/>")
            with open(rf, "w", encoding="utf-8") as f:
                f.write("<routes/>")
            c_net, c_route, c_begin, c_id = sumo_sa_mod._resolve_sumo_files(
                _sumo_stub_config(env_id=None, net_file=nf, route_file=rf), validate_paths=True
            )
            self.assertEqual(c_net, os.path.abspath(nf))
            self.assertEqual(c_route, os.path.abspath(rf))
            self.assertIsNone(c_begin)
            self.assertEqual(c_id, "custom")

    def test_single_agent_lifecycle_kpis_and_render(self):
        created = []

        def _factory(*args, **kwargs):
            env = _FakeSumoEnv(*args, **kwargs)
            created.append(env)
            return env

        with patch.object(sumo_sa_mod, "SumoEnvironment", _factory):
            envs = make_envs(_sumo_stub_config(parallels=2, num_seconds=20, delta_time=5, evaluate_on_done=True))
            self.assertIsInstance(envs, DummyVecEnv)
            self.assertEqual(envs.observation_space.shape, (11,))
            self.assertEqual(envs.action_space.n, 4)
            self.assertEqual(envs.max_episode_steps, 4)
            self.assertEqual(len(created), 2)
            self.assertTrue(all(e.single_agent for e in created))
            self.assertTrue(all(e.render_mode is None for e in created))

            obs, _ = envs.reset()
            self.assertEqual(obs.shape, (2, 11))
            self.assertEqual(obs.dtype, np.float32)

            # Verify scalar/array discrete actions across steps until horizon=4
            for step_i in range(3):
                _, rews, terms, truncs, infos = envs.step(np.array([step_i % 4, (step_i + 1) % 4], dtype=np.int64))
                self.assertEqual(rews.shape, (2,))
                self.assertFalse(any(terms))
                self.assertFalse(any(truncs))
                self.assertNotIn("kpis", infos[0])

            frames = envs.render("rgb_array")
            self.assertEqual(len(frames), 2)
            self.assertEqual(frames[0].shape, (360, 640, 3))
            self.assertEqual(frames[0].dtype, np.uint8)

            # Final step hits sim_max_time=20 -> truncated=True, KPIs attached, reset_obs captured
            _, _, terms_end, truncs_end, infos_end = envs.step(np.array([3, 0], dtype=np.int64))
            self.assertFalse(any(terms_end))
            self.assertTrue(all(truncs_end))
            for idx_e in range(2):
                self.assertIn("kpis", infos_end[idx_e])
                self.assertIn("reset_obs", infos_end[idx_e])
                kpis = infos_end[idx_e]["kpis"]
                self.assertEqual(kpis["episode_steps"], 4.0)
                self.assertIn("mean_waiting_time", kpis)
                self.assertIn("mean_stopped_vehicles", kpis)
                self.assertIn("mean_speed", kpis)

            envs.close()
            envs.close()
            self.assertEqual(created[0].close_calls, 1)
            self.assertEqual(created[1].close_calls, 1)

    def test_direct_action_input_types_and_truncation_cap(self):
        with patch.object(sumo_sa_mod, "SumoEnvironment", _FakeSumoEnv):
            raw_env = sumo_sa_mod.SUMO_Env(_sumo_stub_config(num_seconds=100, delta_time=5, max_episode_steps=2))
            self.assertEqual(raw_env.max_episode_steps, 2)
            raw_env.reset()
            _, _, term1, trunc1, _ = raw_env.step(np.int64(1))
            self.assertFalse(term1)
            self.assertFalse(trunc1)
            _, _, term2, trunc2, _ = raw_env.step(np.array([2], dtype=np.int64))
            self.assertFalse(term2)
            self.assertTrue(trunc2)
            raw_env.close()

    def test_stub_configs_end_to_end_smoke(self):
        with patch.object(sumo_sa_mod, "SumoEnvironment", _FakeSumoEnv), _temp_workdir():
            for algo in ("dqn", "ddqn", "dueldqn", "ppo", "a2c"):
                with self.subTest(algo=algo):
                    overrides = dict(
                        dl_toolbox="torch",
                        device="cpu",
                        parallels=2,
                        num_seconds=20,
                        delta_time=5,
                        running_steps=16,
                        eval_interval=8,
                        test_episode=1,
                        render=False,
                    )
                    if algo in ("ppo", "a2c"):
                        overrides.update(horizon_size=4, n_epochs=1, n_minibatch=2)
                    else:
                        overrides.update(buffer_size=32, batch_size=4, start_training=4, training_frequency=2)

                    runner = get_runner(
                        algo=algo,
                        env="sumo",
                        env_id="2way-single-intersection",
                        parser_args=Namespace(**overrides),
                    )
                    runner.run(mode="benchmark", running_steps=16, eval_interval=8, test_episodes=1)


@unittest.skipUnless(_has_real_sumo(), "sumo-rl / eclipse-sumo is not installed")
class TestSUMOIntegration(unittest.TestCase):
    SCENARIO = "2way-single-intersection"

    def test_real_sumo_env_lifecycle_and_kpis(self):
        env = sumo_sa_mod.SUMO_Env(
            _sumo_stub_config(
                env_id=self.SCENARIO,
                num_seconds=100,
                delta_time=5,
                evaluate_on_done=True,
            )
        )
        try:
            self.assertEqual(env.observation_space.shape, (21,))
            self.assertEqual(env.action_space.n, 4)
            self.assertEqual(env.max_episode_steps, 20)

            obs, info = env.reset()
            self.assertEqual(obs.shape, (21,))
            self.assertEqual(obs.dtype, np.float32)
            self.assertIsInstance(info, dict)

            steps = 0
            last_info = {}
            while True:
                obs, rew, term, trunc, last_info = env.step(steps % env.action_space.n)
                steps += 1
                self.assertEqual(obs.shape, (21,))
                self.assertEqual(obs.dtype, np.float32)
                self.assertTrue(np.isfinite(rew))
                if term or trunc:
                    self.assertFalse(term)
                    self.assertTrue(trunc)
                    break

            self.assertEqual(steps, 20)
            self.assertIn("kpis", last_info)
            self.assertEqual(last_info["kpis"]["episode_steps"], 20.0)
            self.assertIn("mean_waiting_time", last_info["kpis"])

            frame = env.render("rgb_array")
            self.assertEqual(frame.shape, (360, 640, 3))
            self.assertEqual(frame.dtype, np.uint8)
        finally:
            env.close()
            env.close()

    def test_real_sumo_dummy_vec_env_parallel(self):
        envs = make_envs(
            _sumo_stub_config(
                env_id=self.SCENARIO,
                parallels=2,
                vectorize="DummyVecEnv",
                num_seconds=50,
                delta_time=5,
                evaluate_on_done=True,
            )
        )
        try:
            self.assertEqual(envs.max_episode_steps, 10)
            obs, _ = envs.reset()
            self.assertEqual(obs.shape, (2, 21))
            next_obs, rews, terms, truncs, _ = envs.step(np.array([0, 1], dtype=np.int64))
            self.assertEqual(next_obs.shape, (2, 21))
            self.assertEqual(rews.shape, (2,))
            self.assertFalse(any(terms))
            self.assertFalse(any(truncs))

            frames = envs.render("rgb_array")
            self.assertEqual(len(frames), 2)
            self.assertEqual(frames[0].shape, (360, 640, 3))
            self.assertEqual(frames[0].dtype, np.uint8)
        finally:
            envs.close()

    def test_real_sumo_drl_smoke_training(self):
        with _temp_workdir():
            for algo in ("dqn", "ppo"):
                with self.subTest(algo=algo):
                    overrides = dict(
                        dl_toolbox="torch",
                        device="cpu",
                        parallels=1,
                        num_seconds=100,
                        delta_time=5,
                        running_steps=40,
                        eval_interval=20,
                        test_episode=1,
                        render=False,
                    )
                    if algo == "ppo":
                        overrides.update(horizon_size=20, n_epochs=1, n_minibatch=2)
                    else:
                        overrides.update(buffer_size=64, batch_size=8, start_training=8, training_frequency=2)

                    runner = get_runner(
                        algo=algo,
                        env="sumo",
                        env_id=self.SCENARIO,
                        parser_args=Namespace(**overrides),
                    )
                    runner.run(mode="benchmark", running_steps=40, eval_interval=20, test_episodes=1)


if __name__ == "__main__":
    unittest.main()
