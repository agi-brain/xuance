import importlib.util
import unittest
from argparse import Namespace

import numpy as np

from xuance import make_envs


@unittest.skipUnless(importlib.util.find_spec("rware") is not None, "rware is not installed")
class TestRoboticWarehouse(unittest.TestCase):
    """Check the global state of the RoboticWarehouse wrapper."""

    def setUp(self):
        config = Namespace(env_name="RoboticWarehouse", env_id="rware-tiny-2ag-v2", env_seed=1,
                           max_episode_steps=100, parallels=2, vectorize="DummyVecMultiAgentEnv",
                           render_mode=None)
        self.envs = make_envs(config)
        self.addCleanup(self.envs.close)

    def _assert_state_matches(self, state, obs):
        """The state holds the observations of all agents, in the order of `agents`."""
        np.testing.assert_array_equal(state, np.concatenate([obs[agent] for agent in self.envs.agents]))
        self.assertTrue(self.envs.state_space.contains(state))

    def test_state_matches_observations(self):
        """The state describes the current step after resetting and after every action."""
        obs, _ = self.envs.reset()
        for _ in range(20):
            for i in range(self.envs.num_envs):
                self._assert_state_matches(self.envs.buf_state[i], obs[i])
            actions = [{agent: space.sample() for agent, space in self.envs.action_space.items()}
                       for _ in range(self.envs.num_envs)]
            obs, *_ = self.envs.step(actions)

    def test_state_does_not_change_without_a_step(self):
        """Reading the state twice returns the same values."""
        self.envs.reset()
        env = self.envs.envs[0]
        np.testing.assert_array_equal(env.state, env.state)

    def test_state_at_the_end_of_an_episode(self):
        """The final state and the state of the next episode belong to their own observations."""
        for env in self.envs.envs:
            env.unwrapped.env.unwrapped.max_steps = 3
        self.envs.reset()
        actions = [{agent: 1 for agent in self.envs.agents} for _ in range(self.envs.num_envs)]
        for _ in range(3):
            obs, _, terminated, _, infos = self.envs.step(actions)
        for i in range(self.envs.num_envs):
            self.assertTrue(all(terminated[i].values()))
            self._assert_state_matches(infos[i]["state"], obs[i])
            self._assert_state_matches(infos[i]["reset_state"], infos[i]["reset_obs"])


if __name__ == "__main__":
    unittest.main()
