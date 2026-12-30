"""Test off-policy evaluation with staggered vector environment resets."""

import unittest
from argparse import Namespace
from contextlib import ExitStack
from tempfile import TemporaryDirectory

from xuance import get_arguments
from xuance.environment import DummyVecEnv
from xuance.environment.single_agent_env.gym import Gym_Env
from xuance.torch.agents import DQN_Agent


class TestOffPolicyEvaluation(unittest.TestCase):
    def test_scores_only_completed_environments(self):
        def make_cartpole(env_seed):
            # Both episodes time out before the pole can fall. Each step earns one point.
            settings = Namespace(env_id="CartPole-v1", env_seed=env_seed, render_mode=None)
            return Gym_Env(settings, max_episode_steps=env_seed)

        with TemporaryDirectory() as directory, ExitStack() as cleanup:
            config = get_arguments(
                "dqn", "classic_control", "CartPole-v1",
                parser_args=Namespace(device="cpu", render=False, parallels=2, log_dir=directory),
            )
            envs = DummyVecEnv([make_cartpole, make_cartpole], env_seed=2)
            cleanup.callback(envs.close)
            agent = DQN_Agent(config, envs)
            cleanup.callback(agent.finish)

            # At steps 2, 3 and 4, envs 0, 1 and 0 finish respectively.
            scores = agent.test(test_episodes=3, test_envs=envs, close_envs=False)
            self.assertEqual(scores, [2, 3, 2])
