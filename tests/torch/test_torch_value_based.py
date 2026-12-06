# Test the value-based algorithms with PyTorch.

from argparse import Namespace
from xuance import get_runner
import unittest

run_mode = "benchmark"  # Choices: "train", "test", "benchmark"

running_steps = 10000
eval_interval = 5000
device = 'cuda:0'
args = Namespace(dl_toolbox='torch', device=device, 
                 running_steps=running_steps, eval_interval=eval_interval)
env_name = "classic_control"
env_id = "CartPole-v1"


class TestValueBaseAlgo(unittest.TestCase):
    def test_c51dqn(self):
        runner = get_runner(algo="c51", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_ddqn(self):
        runner = get_runner(algo="ddqn", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_dqn(self):
        runner = get_runner(algo="dqn", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_drqn(self):
        runner = get_runner(algo="drqn", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_dueldqn(self):
        runner = get_runner(algo="dueldqn", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_noisydqn(self):
        runner = get_runner(algo="noisydqn", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_perdqn(self):
        runner = get_runner(algo="perdqn", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_qrdqn(self):
        runner = get_runner(algo="qrdqn", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)

    def test_rainbowdqn(self):
        runner = get_runner(algo="rainbow", env=env_name, env_id=env_id, parser_args=args)
        runner.run(mode=run_mode, running_steps=running_steps, eval_interval=eval_interval)


if __name__ == "__main__":
    unittest.main()
