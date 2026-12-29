import argparse
import numpy as np
import gymnasium as gym
from contextlib import ExitStack

import torch

from xuance.environment.vector_envs.native.native_vec_env import NativeVecEnv

try:
    from isaaclab.app import launch_simulation, add_launcher_args
    import isaaclab_tasks
    from isaaclab_tasks.utils import parse_env_cfg
except:
    pass


class IsaacLabEnv(NativeVecEnv):
    data_backend = "torch"

    def __init__(self, config):
        parser = argparse.ArgumentParser()
        add_launcher_args(parser)
        args_cli = parser.parse_args(["--viz", "newton_gl" if config.render is True else "none"])

        env_cfg = parse_env_cfg(
            task_name=config.env_id,
            device=config.device,
            num_envs=config.parallels,
            overrides=["physics=newton_mjwarp"],
        )
        env_cfg.compute_final_obs = True

        self.stack = ExitStack()
        self.stack.enter_context(launch_simulation(env_cfg, args_cli))
        self.config = config
        self.env = gym.make(config.env_id, cfg=env_cfg)
        self.stack.callback(self.env.close)

        observation_space = self.env.unwrapped.single_observation_space["policy"]
        action_space = self.env.unwrapped.single_action_space

        super().__init__(
            num_envs=config.parallels,
            observation_space=observation_space,
            action_space=action_space,
        )
        self.device = config.device

    def reset(self):
        obs, raw_info = self.env.reset()
        self.buf_obs = obs["policy"]
        info = raw_info.copy()

        self._episode_step = np.zeros([self.num_envs])
        self._episode_score = 0
        info["episode_steps"] = self._episode_step
        info["episode_rewards"] = self._episode_score

        return obs["policy"], info

    def step(self, actions):

        obs, rewards, terminated, truncated, raw_info = self.env.step(actions)
        self.buf_obs = obs["policy"]
        info = raw_info.copy()

        self._episode_step += 1
        self._episode_score += rewards
        info["episode_steps"] = self._episode_step
        info["episode_rewards"] = self._episode_score

        done = terminated | truncated
        if "final_obs" in info:
            info["final_indices"] = torch.where(done)[0]
            info["final_obs"] = info["final_obs"]["policy"][info["final_indices"]]

        return obs["policy"], rewards, terminated, truncated, info

    def close_extras(self):
        self.closed = True
        self.stack.close()
