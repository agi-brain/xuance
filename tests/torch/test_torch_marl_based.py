# Test the MARL-based algorithms with PyTorch.

from argparse import Namespace
from copy import deepcopy
from xuance import get_runner
import unittest

run_mode = "benchmark"  # Choices: "train", "test", "benchmark"

running_steps = 200
eval_interval = 100
device = 'cuda:0'
args = Namespace(dl_toolbox='torch', device=device,
                 running_steps=running_steps, eval_interval=eval_interval,
                 parallels=2, buffer_size=32, batch_size=8, start_training=50,
                 n_epochs=1, n_minibatch=1, test_episode=1, render=False)
env_name = "mpe"
env_id = "simple_spread_v3"

# args.use_rnn = False
# args.use_parameter_sharing = False
# args.use_actions_mask = False

# if args.use_rnn:
#     args.representation = "Basic_RNN"
# else:
#     args.representation = "Basic_MLP"


class TestMARL_Algo(unittest.TestCase):
    def test_coma(self):
        runner = get_runner(algo="coma", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    # def test_commnet(self):
    #     runner = get_runner(algo="commnet", env=env_name, env_id=env_id, parser_args=args)
    #     runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    # def test_dcg(self):
    #     runner = get_runner(algo="dcg", env=env_name, env_id=env_id, parser_args=args)
    #     runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_iac_continuous(self):
        args_continuous = deepcopy(args)
        args_continuous.continuous_action = True
        args_continuous.policy = "Gaussian_MAAC_Policy"
        runner = get_runner(algo="iac", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_iac_discrete(self):
        args_continuous = deepcopy(args)
        args_continuous.continuous_action = False
        args_continuous.policy = "Categorical_MAAC_Policy"
        runner = get_runner(algo="iac", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    # def test_ic3net(self):
    #     runner = get_runner(algo="ic3net", env=env_name, env_id=env_id, parser_args=args)
    #     runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_iddpg(self):
        runner = get_runner(algo="iddpg", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_ippo_continuous(self):
        args_continuous = deepcopy(args)
        args_continuous.continuous_action = True
        args_continuous.policy = "Gaussian_MAAC_Policy"
        runner = get_runner(algo="ippo", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_ippo_discrete(self):
        args_continuous = deepcopy(args)
        args_continuous.continuous_action = False
        args_continuous.policy = "Categorical_MAAC_Policy"
        runner = get_runner(algo="ippo", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_iql(self):
        runner = get_runner(algo="iql", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_isac(self):
        runner = get_runner(algo="isac", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_isac_discrete(self):
        args_continuous = deepcopy(args)
        args_continuous.continuous_action = False
        args_continuous.learner = "ISACDIS_Learner"
        runner = get_runner(algo="isac", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_maddpg(self):
        runner = get_runner(algo="maddpg", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_mappo_continuous(self):
        args_continuous = deepcopy(args)
        args_continuous.continuous_action = True
        args_continuous.policy = "Gaussian_MAAC_Policy"
        runner = get_runner(algo="mappo", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_mappo_discrete(self):
        args_continuous = deepcopy(args)
        args_continuous.continuous_action = False
        args_continuous.policy = "Categorical_MAAC_Policy"
        runner = get_runner(algo="mappo", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_masac(self):
        runner = get_runner(algo="masac", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_masac_discrete(self):
        args_continuous = deepcopy(args)
        args_continuous.continuous_action = False
        args_continuous.learner = "MASACDIS_Learner"
        runner = get_runner(algo="masac", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_itd3(self):
        runner = get_runner(algo="itd3", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_matd3(self):
        runner = get_runner(algo="matd3", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_mfac(self):
        runner = get_runner(algo="mfac", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_mfq(self):
        runner = get_runner(algo="mfq", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_qmix(self):
        runner = get_runner(algo="qmix", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_qtran(self):
        runner = get_runner(algo="qtran", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    # def test_tarmac(self):
    #     runner = get_runner(algo="tarmac", env=env_name, env_id=env_id, parser_args=args)
    #     runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_vdac_continuous(self):
        args_continuous = deepcopy(args)
        args_continuous.continuous_action = True
        args_continuous.policy = "Gaussian_MAAC_Policy"
        runner = get_runner(algo="vdac", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_vdac_discrete(self):
        args_continuous = deepcopy(args)
        args_continuous.continuous_action = False
        args_continuous.policy = "Categorical_MAAC_Policy"
        runner = get_runner(algo="vdac", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_vdn(self):
        runner = get_runner(algo="vdn", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_wqmix(self):
        runner = get_runner(algo="wqmix", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)


if __name__ == "__main__":
    unittest.main()
