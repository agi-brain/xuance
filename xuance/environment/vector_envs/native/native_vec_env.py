import numpy as np
from abc import abstractmethod
from gymnasium.spaces import Dict
from xuance.environment.utils import space2shape, combined_shape
from xuance.environment.vector_envs.vector_env import VecEnv, AlreadySteppingError


class NativeVecEnv(VecEnv):
    """Base class for natively batched/vectorized single-agent simulators.

    Subclasses wrap a single simulator instance that executes ``num_envs``
    environments in parallel (e.g., GPU-batched physics simulators such as Genesis)
    while exposing XuanCe's standard single-agent vectorized environment contract.
    """

    def __init__(self, num_envs, observation_space, action_space):
        super().__init__(num_envs, observation_space, action_space)
        self.waiting = False
        self.actions = None
        self.is_tensor_env = False
        self.max_episode_steps = getattr(self, "max_episode_steps", None)
        self.obs_shape = space2shape(self.observation_space)
        self.buf_obs = None
        self.buf_terminated = None
        self.buf_truncated = None
        self.buf_rewards = None
        self.buf_info = [{} for _ in range(self.num_envs)]

    def _init_buffers(self):
        """Allocate default NumPy per-environment buffers after spaces are populated."""
        if isinstance(self.observation_space, Dict):
            self.buf_obs = {
                k: np.zeros(combined_shape(self.num_envs, v), dtype=np.float32)
                for k, v in self.obs_shape.items()
            }
        else:
            self.buf_obs = np.zeros(combined_shape(self.num_envs, self.obs_shape), dtype=np.float32)
        self.buf_terminated = np.zeros((self.num_envs,), dtype=np.bool_)
        self.buf_truncated = np.zeros((self.num_envs,), dtype=np.bool_)
        self.buf_rewards = np.zeros((self.num_envs,), dtype=np.float32)
        self.buf_info = [{} for _ in range(self.num_envs)]

    def step_async(self, actions):
        """Queue batched actions for the next vectorized step."""
        if self.waiting:
            raise AlreadySteppingError
        listify = True
        try:
            if not isinstance(actions, dict) and len(actions) == self.num_envs:
                listify = False
        except TypeError:
            pass
        if not listify:
            self.actions = actions
        else:
            assert self.num_envs == 1, (
                f"actions {actions} is either not batched or has a wrong size - "
                f"cannot match to {self.num_envs} environments"
            )
            self.actions = [actions]
        self.waiting = True

    @abstractmethod
    def reset(self):
        raise NotImplementedError

    @abstractmethod
    def step_wait(self):
        raise NotImplementedError

    @abstractmethod
    def close_extras(self):
        raise NotImplementedError
