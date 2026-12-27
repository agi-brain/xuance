import numpy as np
from gymnasium.spaces import Dict
from xuance.environment.utils import space2shape, combined_shape
from xuance.environment.vector_envs.vector_env import VecEnv, AlreadySteppingError, NotSteppingError


class DummyVecEnv(VecEnv):
    """
    VecEnv that does runs multiple environments sequentially, that is,
    the step and reset commands are send to one environment at a time.
    Useful when debugging and when num_env == 1 (in the latter case,
    avoids communication overhead)
    Parameters:
        env_fns: environment function.
        env_seed: the random seed for the first environment.
    """

    def __init__(self, env_fns, env_seed):
        self.waiting = False
        self.closed = False
        self.envs = [fn(env_seed=env_seed + inx_env) for inx_env, fn in enumerate(env_fns)]
        env = self.envs[0]
        VecEnv.__init__(self, len(env_fns), env.observation_space, env.action_space)

        self.obs_shape = space2shape(self.observation_space)
        if isinstance(self.observation_space, Dict):
            self.buf_obs = {k: np.zeros(combined_shape(self.num_envs, v)) for k, v in
                            zip(self.obs_shape.keys(), self.obs_shape.values())}
        else:
            self.buf_obs = np.zeros(combined_shape(self.num_envs, self.obs_shape), dtype=np.float32)
        self.buf_terminated = np.zeros((self.num_envs,), dtype=np.bool_)
        self.buf_truncated = np.zeros((self.num_envs,), dtype=np.bool_)
        self.buf_rewards = np.zeros((self.num_envs,), dtype=np.float32)
        self.buf_info = [{} for _ in range(self.num_envs)]

        self.actions = None
        self.max_episode_steps = env.max_episode_steps
        self.current_steps = np.zeros((self.num_envs,), dtype=np.int64)
        self.episode_rewards = np.zeros((self.num_envs,), dtype=np.float32)

    def reset(self):
        for e in range(self.num_envs):
            obs, info = self.envs[e].reset()
            self._save_obs(e, obs)
            self._save_infos(e, info)
        self.buf_terminated = np.zeros((self.num_envs,), dtype=np.bool_)
        self.buf_truncated = np.zeros((self.num_envs,), dtype=np.bool_)
        self.buf_rewards = np.zeros((self.num_envs,), dtype=np.float32)
        self.current_steps = np.zeros((self.num_envs,), dtype=np.int64)
        self.episode_rewards = np.zeros((self.num_envs,), dtype=np.float32)
        return self.buf_obs.copy(), self.buf_info.copy()

    def step_async(self, actions):
        if self.waiting:
            raise AlreadySteppingError
        listify = True
        try:
            if len(actions) == self.num_envs:
                listify = False
        except TypeError:
            pass
        if not listify:
            self.actions = actions
        else:
            assert self.num_envs == 1, "actions {} is either not a list or has a wrong size - cannot match to {} environments".format(
                actions, self.num_envs)
            self.actions = [actions]
        self.waiting = True

    def step_wait(self):
        if not self.waiting:
            raise NotSteppingError

        final_indices = []
        final_obs = []

        for e in range(self.num_envs):

            obs, reward, terminated, truncated, info = self.envs[e].step(self.actions[e])

            self.buf_rewards[e] = reward
            self.buf_terminated[e] = terminated
            self.buf_truncated[e] = truncated

            self.current_steps[e] += 1
            self.episode_rewards[e] += reward

            if terminated or truncated:
                final_indices.append(e)
                final_obs.append(obs.copy())

                obs, info = self.envs[e].reset()

            self._save_obs(e, obs)
            self._save_infos(e, info)

        self.waiting = False

        infos = {
            "envs_info": self.buf_info.copy(),
        }

        if final_indices:
            infos.update({
                "final_indices": np.asarray(final_indices, dtype=np.int64),
                "final_obs": np.stack(final_obs),
                "episode_steps": self.current_steps.copy(),
                "episode_rewards": self.episode_rewards.copy(),
            })
            # clear episode steps count and cumulated rewards
            self.current_steps[final_indices] = 0
            self.episode_rewards[final_indices] = 0.0

        return (self.buf_obs.copy(), self.buf_rewards.copy(), self.buf_terminated.copy(), self.buf_truncated.copy(),
                infos)

    def close_extras(self):
        self.closed = True
        for env in self.envs:
            try:
                env.close()
            except:
                pass

    def render(self, mode):
        return [env.render(mode) for env in self.envs]

    # save observation of indexes of e environment
    def _save_obs(self, e, obs):
        if isinstance(self.observation_space, Dict):
            for k in self.obs_shape.keys():
                self.buf_obs[k][e] = obs[k]
        else:
            self.buf_obs[e] = obs

    def _save_infos(self, e, info):
        self.buf_info[e] = info


class DummyVecEnv_Atari(DummyVecEnv):
    def __init__(self, env_fns, env_seed):
        super(DummyVecEnv_Atari, self).__init__(env_fns, env_seed)
        self.buf_obs = np.zeros(combined_shape(self.num_envs, self.obs_shape), dtype=np.uint8)
