from xuance.environment.vector_envs.native.native_vec_env import NativeVecEnv
from xuance.environment.utils.isaaclab_utils import make_isaaclab_env



class IsaacLabEnv(NativeVecEnv):

    def __init__(self, config):
        self.config = config
        self.env = make_isaaclab_env(config)

        observation_space = self.env.observation_space
        action_space = self.env.action_space

        super().__init__(
            num_envs=self.env.unwrapped.num_envs,
            observation_space=observation_space,
            action_space=action_space,
        )


    def reset(self):
        obs, info = self.env.reset()
        self.buf_obs = self._process_obs(obs)
        self.buf_info = self._process_info(info)

        return self.buf_obs, self.buf_info

    def step_wait(self):
        actions = self._process_actions(self.actions)

        obs, rewards, terminated, truncated, info = (
            self.env.step(actions)
        )

        return self._process_transition(
            obs, rewards, terminated, truncated, info
        )

    def close_extras(self):
        self.env.close()


