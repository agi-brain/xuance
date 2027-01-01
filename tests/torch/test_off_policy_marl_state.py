"""Check the transitions that off-policy MARL agents store when parallel environments end at different steps."""

import unittest
from argparse import Namespace
from contextlib import ExitStack, contextmanager
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from gymnasium.spaces import Box, Discrete

from xuance import get_arguments, make_envs
from xuance.environment import REGISTRY_MULTI_AGENT_ENV, RawMultiAgentEnv
from xuance.torch.agents import MFQ_Agents, QMIX_Agents

AGENTS = {"qmix": QMIX_Agents, "mfq": MFQ_Agents}


class MaskedEnv(RawMultiAgentEnv):
    """The observation is the step counter, and the counter decides which action is not available."""

    def __init__(self, config):
        super().__init__()
        self.agents = ["agent_0", "agent_1"]
        self.num_agents = 2
        self.observation_space = {key: Box(-np.inf, np.inf, (1,)) for key in self.agents}
        self.action_space = {key: Discrete(5) for key in self.agents}
        self.state_space = Box(-np.inf, np.inf, (2,))
        self.max_episode_steps = 25
        self.counter = 0

    def _observe(self):
        return {key: np.array([self.counter], dtype=np.float32) for key in self.agents}

    def reset(self):
        self.counter = 0
        return self._observe(), {}

    def step(self, actions):
        self.counter += 1
        rewards = {key: 0.0 for key in self.agents}
        terminated = {key: False for key in self.agents}
        return self._observe(), rewards, terminated, self.counter >= self.max_episode_steps, {}

    def state(self):
        return np.full(2, self.counter, dtype=np.float32)

    def avail_actions(self):
        return {key: np.arange(5) != self.counter % 5 for key in self.agents}

    def render(self, *args):
        return None

    def close(self):
        return None


class TestOffPolicyMARLState(unittest.TestCase):
    """In MPE the global state is the observations of all agents joined together."""

    def test_state_belongs_to_its_own_environment(self):
        """An environment that ends must not change the states stored for the others."""
        for algo in AGENTS:
            with self.subTest(algo=algo), self._agent(algo) as agent:
                agent.train(train_steps=12)
                self._compare_states(agent, steps=12)

    def test_first_transition_uses_pre_step_inputs(self):
        """DummyVec replaces entries in its buffers while the agents are stepping."""
        for algo in AGENTS:
            with self.subTest(algo=algo), self._agent(algo) as agent:
                observations = [{k: np.array(v) for k, v in obs.items()} for obs in agent.train_envs.buf_obs]
                agent.train(train_steps=1)
                for key in agent.agent_keys:
                    np.testing.assert_array_equal(agent.memory.data["obs"][key][:, 0],
                                                  np.stack([obs[key] for obs in observations]))

    def test_evaluation_keeps_the_training_states(self):
        """Episodes that end in the evaluation environments must not touch the training environments."""
        for algo in AGENTS:
            with self.subTest(algo=algo), self._agent(algo) as agent:
                agent.train(train_steps=4)
                test_envs = self._make_envs(agent.config)
                agent.run_episodes(n_episodes=2, run_envs=test_envs, test_mode=True)
                agent.train(train_steps=4)
                self._compare_states(agent, steps=8)

    def test_recurrent_episodes(self):
        """Every step of a stored episode keeps the state of the environment that produced it."""
        for algo in AGENTS:
            with self.subTest(algo=algo), self._agent(algo, recurrent=True) as agent:
                agent.run_episodes(n_episodes=4, test_mode=False, close_envs=False)
                data = agent.memory.data
                filled = data["filled"].astype(bool)
                self.assertGreater(filled.sum(), 0)
                observations = np.concatenate([data["obs"][key] for key in agent.agent_keys], axis=-1)
                steps = filled.shape[1]
                np.testing.assert_array_equal(data["state"][:, :steps][filled],
                                              observations[:, :steps][filled])

    def test_action_masks(self):
        """The stored masks belong to the observations stored next to them, also in the first transition."""
        for algo in AGENTS:
            with (self.subTest(algo=algo), patch.dict(REGISTRY_MULTI_AGENT_ENV, {"masked": MaskedEnv}),
                  self._agent(algo, env_name="masked", use_actions_mask=True) as agent):
                agent.train(train_steps=12)
                data = agent.memory.data
                for key in agent.agent_keys:
                    for mask, obs in (("avail_actions", "obs"), ("avail_actions_next", "obs_next")):
                        np.testing.assert_array_equal(data[mask][key][:, :12],
                                                      np.arange(5) != data[obs][key][:, :12] % 5)

    def test_recurrent_action_masks(self):
        """The first, the last and every other mask of an episode belong to their own step."""
        for algo in AGENTS:
            with (self.subTest(algo=algo), patch.dict(REGISTRY_MULTI_AGENT_ENV, {"masked": MaskedEnv}),
                  self._agent(algo, recurrent=True, env_name="masked", use_actions_mask=True) as agent):
                agent.run_episodes(n_episodes=4, test_mode=False, close_envs=False)
                data = agent.memory.data
                for episode in range(agent.memory.size):
                    length = int(data["filled"][episode].sum())
                    self.assertGreater(length, 0)
                    for key in agent.agent_keys:
                        # The stored episode also holds the observation and the mask after the last step.
                        counter = np.arange(length + 1)
                        np.testing.assert_array_equal(data["obs"][key][episode, :length + 1, 0], counter)
                        np.testing.assert_array_equal(data["avail_actions"][key][episode, :length + 1],
                                                      np.arange(5) != counter[:, None] % 5)

    def _compare_states(self, agent, steps):
        data = agent.memory.data
        for state, obs in (("state", "obs"), ("state_next", "obs_next")):
            expected = np.concatenate([data[obs][key][:, :steps] for key in agent.agent_keys], axis=-1)
            np.testing.assert_array_equal(data[state][:, :steps], expected)

    def _make_envs(self, config):
        envs = make_envs(config)
        for env, limit in zip(envs.envs, (5, 3)):
            env.env.max_episode_steps = limit
        envs.reset()
        return envs

    @contextmanager
    def _agent(self, algo, recurrent=False, **kwargs):
        with TemporaryDirectory() as directory, ExitStack() as cleanup:
            settings = dict(
                env_id="simple_reference_v3", device="cpu", render=False, parallels=2, buffer_size=40, batch_size=4,
                log_dir=directory, use_rnn=recurrent, use_global_state=True,
            )
            if recurrent:
                settings["representation"] = "Basic_RNN"
            settings.update(kwargs)
            # Load the MPE config file of the algorithm, then choose the scenario with env_id.
            config = get_arguments(algo, "mpe", "simple_spread_v3", parser_args=Namespace(**settings))
            envs = self._make_envs(config)
            cleanup.callback(envs.close)
            agent = AGENTS[algo](config, envs)
            cleanup.callback(agent.finish)
            yield agent


if __name__ == "__main__":
    unittest.main()
