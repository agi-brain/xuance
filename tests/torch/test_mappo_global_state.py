"""Exercise MAPPO rollout and bootstrap values on CPU."""

import unittest
from argparse import Namespace
from contextlib import ExitStack, contextmanager
from itertools import product
from tempfile import TemporaryDirectory

import numpy as np
import torch

from xuance import get_arguments, make_envs
from xuance.torch.agents import MAPPO_Agents


class TestMAPPOGlobalState(unittest.TestCase):
    """Check the critic's state input independently of the sampled actions."""

    def test_rollout_and_bootstrap_values(self):
        """Use a linear critic to read out each environment's state directly."""
        for shared, recurrent, use_state in product((True, False), repeat=3):
            case = self.subTest(shared=shared, recurrent=recurrent, use_state=use_state)
            with case, self._agent(shared, recurrent, use_state) as agent:
                self._compare_values(agent, agent.train_envs, use_state)

    def test_first_transition_uses_pre_step_inputs(self):
        """DummyVec replaces entries in its buffers while the agents are stepping."""
        with self._agent(shared=True, recurrent=False, use_state=True) as agent:
            envs = agent.train_envs
            states = np.stack(envs.buf_state)
            observations = {key: np.stack([obs[key] for obs in envs.buf_obs]) for key in agent.agent_keys}
            agent.train(train_steps=1)

            data = agent.memory.data
            np.testing.assert_array_equal(data["state"][:, 0], states)
            for key in agent.agent_keys:
                np.testing.assert_array_equal(data["obs"][key][:, 0], observations[key])

    def test_staggered_truncation(self):
        """The next episode starts with its own state even when another env continues."""
        with self._agent(shared=False, recurrent=True, use_state=True) as agent:
            envs = agent.train_envs
            for env, limit in zip(envs.envs, (5, 3)):
                env.env.max_episode_steps = limit
            agent.run_episodes(n_episodes=3, test_mode=False, close_envs=False)

            # The third completed episode is the second episode of environment 1.
            data = agent.memory.data
            for episode in (0, 1, 2):
                expected = np.concatenate([data["obs"][key][episode, 0] for key in agent.agent_keys])
                np.testing.assert_array_equal(data["state"][episode, 0], expected)
            np.testing.assert_array_equal(envs.buf_state[1], envs.buf_info[1]["reset_state"])

    def test_shared_recurrent_reset(self):
        """Reset every agent in the selected environment and leave the others intact."""
        with self._agent(shared=True, recurrent=True, use_state=False) as agent:
            actors, critics = agent.init_rnn_states(2)
            group = agent.group_keys[0]
            for state in (actors[group], critics[group][group]):
                state.hidden_states.fill_(1)
            actors, critics = agent.init_rnn_states_item(1, actors, critics)
            for state in (actors[group], critics[group][group]):
                self.assertTrue(torch.all(state.hidden_states[:, :2] == 1))
                self.assertTrue(torch.all(state.hidden_states[:, 2:] == 0))

    @contextmanager
    def _agent(self, shared, recurrent, use_state):
        with TemporaryDirectory() as directory, ExitStack() as cleanup:
            # Use the MPE defaults with two agents sharing the same observation space.
            config = get_arguments(
                "mappo", "mpe", "simple_spread_v3",
                parser_args=Namespace(
                    env_id="simple_reference_v3", device="cpu", render=False,
                    vectorize="DummyVecMultiAgentEnv", parallels=2, buffer_size=4,
                    log_dir=directory, continuous_action=False, critic_hidden_size=[],
                    use_global_state=use_state, use_parameter_sharing=shared,
                    use_rnn=recurrent, representation="Basic_RNN" if recurrent else "Basic_MLP",
                    identity_embedding_mode="one_hot",
                ),
            )
            envs = make_envs(config)
            cleanup.callback(envs.close)
            agent = MAPPO_Agents(config, envs)
            cleanup.callback(agent.finish)
            yield agent

    def _compare_values(self, agent, envs, use_state):
        # Identify agents by the final one-hot feature or their own critic's bias.
        with torch.no_grad():
            for i, critic in enumerate(agent.model.critics.values()):
                layer = critic.critic_head.values[0]
                layer.weight.zero_()
                layer.bias.fill_(i)
                if agent.use_parameter_sharing:
                    layer.weight[0, -1] = 1
                if use_state:
                    layer.weight[0, 0] = 1

        states = [np.full(envs.state_space.shape, v) for v in (1.5, 3.5)]
        actor_rnn, critic_rnn = agent.init_rnn_states(envs.num_envs)
        output = agent.get_actions(envs.buf_obs, state=states,
                                   rnn_states_actor=actor_rnn, rnn_states_critic=critic_rnn)
        _, bootstrap = agent.values_next(1, envs.buf_obs[1], state=states[1] + 1,
                                         rnn_states_critic=output.rnn_states_critic)

        for i, key in enumerate(agent.agent_keys):
            expected = [i + 1.5, i + 3.5] if use_state else [i, i]
            np.testing.assert_array_equal(output.values[key], expected)
            self.assertEqual(bootstrap[key], i + 4.5 if use_state else i)
