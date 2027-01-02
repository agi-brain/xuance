# Test the policy-based algorithms with PyTorch.

from argparse import Namespace
from copy import deepcopy
from tempfile import TemporaryDirectory
import importlib.util
import math
import numpy as np
import torch
from xuance import get_runner
import unittest

HAS_GYM_PLATFORM = importlib.util.find_spec("gym_platform") is not None

run_mode = "benchmark"  # Choices: "train", "test", "benchmark"

running_steps = 400
eval_interval = 200
device = 'cuda:0'
args = Namespace(dl_toolbox='torch', device=device,
                 running_steps=running_steps, eval_interval=eval_interval,
                 parallels=4, horizon_size=32, n_epochs=1, n_minibatch=1,
                 buffer_size=400, batch_size=16, start_training=100,
                 test_episode=1, render=False)
env_name = "classic_control"
env_id_continuous = "Pendulum-v1"
env_id_discrete = "CartPole-v1"


class TestPolicyBaseAlgo(unittest.TestCase):
    
    """A2C"""
    def test_a2c_continuous(self):
        runner = get_runner(algo="a2c", env=env_name, env_id=env_id_continuous, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_a2c_discrete(self):
        runner = get_runner(algo="a2c", env=env_name, env_id=env_id_discrete, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    """DDPG"""
    def test_ddpg(self):
        runner = get_runner(algo="ddpg", env=env_name, env_id=env_id_continuous, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    """P-DQN"""
    @unittest.skipUnless(HAS_GYM_PLATFORM, "gym_platform is not installed")
    def test_pdqn(self):
        runner = get_runner(algo="pdqn", env='Platform', env_id='Platform-v0', parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    """MP-DQN"""
    @unittest.skipUnless(HAS_GYM_PLATFORM, "gym_platform is not installed")
    def test_mpdqn(self):
        runner = get_runner(algo="mpdqn", env='Platform', env_id='Platform-v0', parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    """SP-DQN"""
    @unittest.skipUnless(HAS_GYM_PLATFORM, "gym_platform is not installed")
    def test_spdqn(self):
        runner = get_runner(algo="spdqn", env='Platform', env_id='Platform-v0', parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)
    
    """NPG"""
    def test_npg_continuous(self):
        runner = get_runner(algo="npg", env=env_name, env_id=env_id_continuous, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_npg_discrete(self):
        runner = get_runner(algo="npg", env=env_name, env_id=env_id_discrete, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    """PG"""
    def test_pg_continuous(self):
        runner = get_runner(algo="pg", env=env_name, env_id=env_id_continuous, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_pg_discrete(self):
        runner = get_runner(algo="pg", env=env_name, env_id=env_id_discrete, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    """PPG"""
    def test_ppg_continuous(self):
        args_ppg = deepcopy(args)
        args_ppg.policy_nepoch = 1
        args_ppg.value_nepoch = 1
        args_ppg.aux_nepoch = 1
        runner = get_runner(algo="ppg", env=env_name, env_id=env_id_continuous, parser_args=args_ppg)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_ppg_discrete(self):
        args_ppg = deepcopy(args)
        args_ppg.policy_nepoch = 1
        args_ppg.value_nepoch = 1
        args_ppg.aux_nepoch = 1
        runner = get_runner(algo="ppg", env=env_name, env_id=env_id_discrete, parser_args=args_ppg)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    """PPO"""
    def test_ppo_continuous(self):
        runner = get_runner(algo="ppo", env=env_name, env_id=env_id_continuous, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_ppo_discrete(self):
        runner = get_runner(algo="ppo", env=env_name, env_id=env_id_discrete, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    """SAC"""
    def test_sac_continuous(self):
        runner = get_runner(algo="sac", env=env_name, env_id=env_id_continuous, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_sac_discrete(self):
        runner = get_runner(algo="sac", env=env_name, env_id=env_id_discrete, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_sac_discrete_automatic_entropy_tuning(self):
        # The Acrobot-v1 config enables automatic entropy tuning, the CartPole-v1 one does not.
        runner = get_runner(algo="sac", env=env_name, env_id="Acrobot-v1", parser_args=args)
        self.assertTrue(runner.config.use_automatic_entropy_tuning)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_sac_discrete_alpha_follows_entropy(self):
        runner = get_runner(algo="sac", env=env_name, env_id="Acrobot-v1", parser_args=args)
        agent = runner.agent
        learner = agent.learner
        n_actions = agent.action_space.n
        self.assertGreater(learner.target_entropy, 0.0)
        self.assertLess(learner.target_entropy, math.log(n_actions))

        batch_size = 8
        obs = np.zeros((batch_size,) + agent.observation_space.shape, dtype=np.float32)
        samples = dict(obs=obs, obs_next=obs,
                       actions=np.zeros(batch_size, dtype=np.int64),
                       rewards=np.zeros(batch_size, dtype=np.float32),
                       terminals=np.zeros(batch_size, dtype=np.float32))
        output_layer = [m for m in agent.model.actor.actor_head.modules() if isinstance(m, torch.nn.Linear)][-1]

        def alpha_change(first_logit):
            with torch.no_grad():
                output_layer.weight.zero_()
                output_layer.bias.zero_()
                output_layer.bias[0] = first_logit
            alpha_before = learner.alpha.item()
            learner.update(**samples)
            return learner.alpha.item() - alpha_before

        # Alpha rises for a nearly deterministic policy and falls for a uniform one.
        self.assertGreater(alpha_change(first_logit=10.0), 0.0)
        # A fresh optimizer state keeps Adam's momentum from the first step out of the second one.
        learner.alpha_optimizer = torch.optim.Adam([learner.log_alpha], lr=1e-3)
        self.assertLess(alpha_change(first_logit=0.0), 0.0)

    """TD3"""
    def test_td3(self):
        runner = get_runner(algo="td3", env=env_name, env_id=env_id_continuous, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    """TRPO"""
    def test_trpo_continuous(self):
        runner = get_runner(algo="trpo", env=env_name, env_id=env_id_continuous, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_trpo_discrete(self):
        runner = get_runner(algo="trpo", env=env_name, env_id=env_id_discrete, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    """GRPO"""
    def _run_grpo(self, env_id):
        with TemporaryDirectory() as directory:
            options = deepcopy(args)
            options.device = "cpu"
            options.log_dir = options.model_dir = directory
            runner = get_runner(algo="grpo", env=env_name, env_id=env_id, parser_args=options)
            runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval,
                       benchmark_result_path=directory)
            self.assertGreater(runner.agent.learner.iterations, 0)

    def test_grpo_continuous(self):
        self._run_grpo(env_id_continuous)

    def test_grpo_discrete(self):
        self._run_grpo(env_id_discrete)

    """TQC"""
    def test_tqc(self):
        runner = get_runner(algo="tqc", env=env_name, env_id=env_id_continuous, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)


if __name__ == "__main__":
    unittest.main()
