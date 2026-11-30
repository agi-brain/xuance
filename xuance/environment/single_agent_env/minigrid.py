from xuance.environment import RawEnvironment
import gymnasium as gym
from gymnasium.spaces import Box
import numpy as np
try:
    from minigrid.wrappers import RGBImgPartialObsWrapper, ImgObsWrapper
except ImportError:
    pass


class MiniGridEnv(RawEnvironment):
    """
    The wrapper of minigrid environment.

    Args:
        config: the configurations for the environment.
    """
    def __init__(self, config):
        super(MiniGridEnv, self).__init__()
        rgb_img_partial_obs_wrapper = getattr(config, "RGBImgPartialObsWrapper", False)
        img_obs_wrapper = getattr(config, "ImgObsWrapper", False)
        self.env = gym.make(config.env_id, render_mode=config.render_mode)
        if rgb_img_partial_obs_wrapper:
            self.env = RGBImgPartialObsWrapper(self.env)
        if img_obs_wrapper:
            self.env = ImgObsWrapper(self.env)
        self.env.reset(seed=config.env_seed)

        self.env_id = config.env_id
        self.render_mode = config.render_mode
        if isinstance(self.env.observation_space, (gym.spaces.Dict, dict)):
            self.image_size = int(np.prod(self.env.observation_space['image'].shape))  # height * width * channels
            self.dim_obs = self.image_size + 1  # direction
        else:
            self.image_size = int(np.prod(self.env.observation_space.shape))
            self.dim_obs = self.image_size
        self.observation_space = Box(low=0, high=255, shape=[self.dim_obs, ], dtype=np.uint8)
        self.action_space = self.env.action_space
        self.max_episode_steps = getattr(self.env.unwrapped, "max_steps", None)
        if self.max_episode_steps is None:
            self.max_episode_steps = self.env.env.env.max_steps

    def close(self):
        """Close the environment."""
        self.env.close()

    def render(self, *args):
        """Return the rendering result"""
        return self.env.render()

    def reset(self):
        """Reset the environment."""
        obs_raw, info = self.env.reset()
        obs = self.flatten_obs(obs_raw)
        return obs, info

    def step(self, actions):
        """Execute the actions and get next observations, rewards, and other information."""
        obs_raw, reward, terminated, truncated, info = self.env.step(actions)
        observation = self.flatten_obs(obs_raw)
        reward *= 10
        return observation, reward, terminated, truncated, info

    def flatten_obs(self, obs_raw):
        """Convert image observation to vectors"""
        if isinstance(obs_raw, dict):
            image = obs_raw['image']
            direction = obs_raw['direction']
            return np.append(image.reshape(-1), direction)
        return np.asarray(obs_raw).reshape(-1)


