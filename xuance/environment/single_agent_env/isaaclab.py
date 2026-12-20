import argparse
import numpy as np
import gymnasium as gym
from contextlib import ExitStack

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
        obs, info = self.env.reset()
        self.buf_obs = obs["policy"]
        self.buf_info = info

        self._episode_step = np.zeros([self.num_envs])
        self._episode_score = 0
        info["episode_step"] = self._episode_step
        info["episode_score"] = self._episode_score

        return self.buf_obs, self.buf_info

    def step(self, actions):

        obs, rewards, terminated, truncated, info = self.env.step(self.actions)

        self._episode_step += 1
        self._episode_score += rewards

        self.buf_obs = obs["policy"]
        self.buf_rewards = rewards
        self.buf_terminated = terminated
        self.buf_truncated = truncated
        self.buf_info = info

        done = terminated | truncated
        if done.any():
            self.buf_info["reset_obs"] = info["final_obs"]["policy"]
            self._episode_step

        return (self.buf_obs.clone(),
                self.buf_rewards.clone(),
                self.buf_terminated.clone(),
                self.buf_truncated.clone(),
                self.buf_info.copy())

    def close_extras(self):
        self.closed = True
        self.stack.close()
