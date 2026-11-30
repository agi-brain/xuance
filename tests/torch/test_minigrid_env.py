# Unit tests for MiniGridEnv wrapper configuration handling.

import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box, Dict, Discrete

import xuance.environment.single_agent_env.minigrid as minigrid_mod


class _StubMiniGridBaseEnv(gym.Env):
    """Minimal Gymnasium Dict-observation stub mimicking MiniGrid."""

    def __init__(self, image_shape=(7, 7, 3), max_steps=100):
        super().__init__()
        self.image_shape = image_shape
        self.max_steps = max_steps
        self.observation_space = Dict(
            {
                "image": Box(low=0, high=255, shape=image_shape, dtype=np.uint8),
                "direction": Discrete(4),
            }
        )
        self.action_space = Discrete(7)
        self.closed = False

    def reset(self, seed=None, options=None):
        obs = {
            "image": np.zeros(self.image_shape, dtype=np.uint8),
            "direction": 2,
        }
        return obs, {}

    def step(self, action):
        obs = {
            "image": np.ones(self.image_shape, dtype=np.uint8),
            "direction": 1,
        }
        return obs, 0.1, False, False, {}

    def close(self):
        self.closed = True


class _StubRGBWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = Dict(
            {
                "image": Box(low=0, high=255, shape=(56, 56, 3), dtype=np.uint8),
                "direction": Discrete(4),
            }
        )

    def observation(self, observation):
        return {
            "image": np.zeros((56, 56, 3), dtype=np.uint8),
            "direction": observation["direction"],
        }


class _StubImgOnlyWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = env.observation_space["image"]

    def observation(self, observation):
        return observation["image"]


class TestMiniGridEnv(unittest.TestCase):
    """Verify MiniGridEnv honors RGBImgPartialObsWrapper and ImgObsWrapper flags."""

    @staticmethod
    def _make_config(rgb_wrapper=False, img_wrapper=False):
        return SimpleNamespace(
            env_id="MiniGrid-Empty-5x5-v0",
            env_seed=1,
            render_mode=None,
            RGBImgPartialObsWrapper=rgb_wrapper,
            ImgObsWrapper=img_wrapper,
        )

    def test_wrappers_disabled_when_false(self):
        base_env = _StubMiniGridBaseEnv()
        rgb_mock = MagicMock(side_effect=_StubRGBWrapper)
        img_mock = MagicMock(side_effect=_StubImgOnlyWrapper)

        with (
            patch.object(minigrid_mod.gym, "make", return_value=base_env),
            patch.object(minigrid_mod, "RGBImgPartialObsWrapper", rgb_mock, create=True),
            patch.object(minigrid_mod, "ImgObsWrapper", img_mock, create=True),
        ):
            env = minigrid_mod.MiniGridEnv(self._make_config(rgb_wrapper=False, img_wrapper=False))

        rgb_mock.assert_not_called()
        img_mock.assert_not_called()
        self.assertEqual(env.observation_space.shape, (7 * 7 * 3 + 1,))
        self.assertEqual(env.max_episode_steps, 100)
        obs, _ = env.reset()
        self.assertEqual(obs.shape, (7 * 7 * 3 + 1,))
        next_obs, reward, _, _, _ = env.step(0)
        self.assertEqual(next_obs.shape, (7 * 7 * 3 + 1,))
        self.assertAlmostEqual(reward, 1.0)
        env.close()

    def test_rgb_wrapper_enabled_when_true(self):
        base_env = _StubMiniGridBaseEnv()
        rgb_mock = MagicMock(side_effect=_StubRGBWrapper)
        img_mock = MagicMock(side_effect=_StubImgOnlyWrapper)

        with (
            patch.object(minigrid_mod.gym, "make", return_value=base_env),
            patch.object(minigrid_mod, "RGBImgPartialObsWrapper", rgb_mock, create=True),
            patch.object(minigrid_mod, "ImgObsWrapper", img_mock, create=True),
        ):
            env = minigrid_mod.MiniGridEnv(self._make_config(rgb_wrapper=True, img_wrapper=False))

        rgb_mock.assert_called_once_with(base_env)
        img_mock.assert_not_called()
        self.assertEqual(env.observation_space.shape, (56 * 56 * 3 + 1,))
        self.assertEqual(env.max_episode_steps, 100)
        obs, _ = env.reset()
        self.assertEqual(obs.shape, (56 * 56 * 3 + 1,))
        env.close()

    def test_img_obs_wrapper_enabled_when_true(self):
        base_env = _StubMiniGridBaseEnv()
        rgb_mock = MagicMock(side_effect=_StubRGBWrapper)
        img_mock = MagicMock(side_effect=_StubImgOnlyWrapper)

        with (
            patch.object(minigrid_mod.gym, "make", return_value=base_env),
            patch.object(minigrid_mod, "RGBImgPartialObsWrapper", rgb_mock, create=True),
            patch.object(minigrid_mod, "ImgObsWrapper", img_mock, create=True),
        ):
            env = minigrid_mod.MiniGridEnv(self._make_config(rgb_wrapper=False, img_wrapper=True))

        rgb_mock.assert_not_called()
        img_mock.assert_called_once_with(base_env)
        self.assertEqual(env.observation_space.shape, (7 * 7 * 3,))
        obs, _ = env.reset()
        self.assertEqual(obs.shape, (7 * 7 * 3,))
        next_obs, _, _, _, _ = env.step(0)
        self.assertEqual(next_obs.shape, (7 * 7 * 3,))
        env.close()

    @unittest.skipUnless(importlib.util.find_spec("minigrid") is not None, "minigrid is not installed")
    def test_real_minigrid_wrapper_flag(self):
        from minigrid.wrappers import RGBImgPartialObsWrapper

        env_plain = minigrid_mod.MiniGridEnv(self._make_config(rgb_wrapper=False, img_wrapper=False))
        self.assertNotIsInstance(env_plain.env, RGBImgPartialObsWrapper)
        self.assertEqual(env_plain.observation_space.shape, (7 * 7 * 3 + 1,))
        env_plain.close()

        env_rgb = minigrid_mod.MiniGridEnv(self._make_config(rgb_wrapper=True, img_wrapper=False))
        self.assertIsInstance(env_rgb.env, RGBImgPartialObsWrapper)
        self.assertGreater(env_rgb.observation_space.shape[0], 7 * 7 * 3 + 1)
        env_rgb.close()


if __name__ == "__main__":
    unittest.main()
