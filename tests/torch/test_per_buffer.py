import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np

from xuance.common import PerOffPolicyBuffer


class TestPerOffPolicyBuffer(unittest.TestCase):
    @staticmethod
    def make_buffer(n_envs=1):
        buffer = PerOffPolicyBuffer(
            observation_space=gym.spaces.Box(-10, 10, shape=(1,), dtype=np.float32),
            action_space=gym.spaces.Discrete(2),
            auxiliary_shape=None,
            n_envs=n_envs,
            buffer_size=5 * n_envs,
            batch_size=3 * n_envs,
            alpha=1.0,
        )
        for step in range(3):
            obs = (np.arange(n_envs, dtype=np.float32) * 5 + step)[:, None]
            buffer.store(obs, np.zeros(n_envs), np.zeros(n_envs), np.zeros(n_envs), obs + 1)
        return buffer

    def test_uniform_sampling_includes_last_transition_per_environment(self):
        buffer = self.make_buffer(n_envs=2)
        with patch("xuance.common.memory_tools.random.random", return_value=0.5):
            batch = buffer.sample(beta=0.4)

        np.testing.assert_array_equal(batch["step_choices"], [[0, 1, 2], [0, 1, 2]])
        np.testing.assert_array_equal(batch["obs"][:, 0], [0, 1, 2, 5, 6, 7])
        np.testing.assert_allclose(batch["weights"], np.ones((2, 3)))

    def test_last_stratum_cannot_sample_padding(self):
        buffer = self.make_buffer()
        # Adding a draw just below one to the final stratum can round up.
        draws = [0.5, 0.5, np.nextafter(1.0, 0.0)]
        with patch("xuance.common.memory_tools.random.random", side_effect=draws):
            batch = buffer.sample(beta=0.4)
        np.testing.assert_array_equal(batch["step_choices"], [[0, 1, 2]])

    def test_normalized_importance_weights_depend_on_beta(self):
        buffer = self.make_buffer()
        buffer.update_priorities(np.array([[0, 1, 2]]), np.array([1.0, 4.0, 1.0]))

        with patch("xuance.common.memory_tools.random.random", return_value=0.25):
            for beta, weight in [(0.5, 0.5), (1.0, 0.25)]:
                with self.subTest(beta=beta):
                    batch = buffer.sample(beta=beta)
                    np.testing.assert_array_equal(batch["step_choices"], [[0, 1, 1]])
                    np.testing.assert_allclose(batch["weights"], [[1.0, weight, weight]])
