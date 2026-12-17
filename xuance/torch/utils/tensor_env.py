import torch
import numpy as np
from typing import Union
from torch import Tensor
from xuance.environment.vector_envs import DummyVecEnv, SubprocVecEnv, DummyVecMultiAgentEnv, SubprocVecMultiAgentEnv


class TensorEnvWrapper:
    def __init__(
            self,
            vec_envs: Union[DummyVecEnv, SubprocVecEnv],
            device: Union[torch.device, str] = torch.device("cpu")
    ):
        self.envs = vec_envs
        self.device = torch.device(device)
        self.num_envs = vec_envs.num_envs
        self.observation_space = vec_envs.observation_space
        self.action_space = vec_envs.action_space
        self.is_tensor_env = bool(getattr(vec_envs, "is_tensor_env", False))

    def _to_tensor(self, data, dtype=torch.float32):
        if isinstance(data, dict):
            return {k: self._to_tensor(v, dtype=dtype) for k, v in data.items()}
        if isinstance(data, torch.Tensor):
            if data.device == self.device and (dtype is None or data.dtype == dtype):
                return data
            return data.to(device=self.device, dtype=dtype) if dtype is not None else data.to(device=self.device)
        return torch.as_tensor(data, dtype=dtype, device=self.device)

    @property
    def max_episode_steps(self):
        return self.envs.max_episode_steps

    @property
    def buf_obs(self):
        return self._to_tensor(self.envs.buf_obs)

    def reset(self) -> (Tensor, dict):
        obs, infos = self.envs.reset()
        return self._to_tensor(obs), infos

    def step(self, actions: Union[Tensor, np.ndarray]) -> (Tensor, Tensor, Tensor, Tensor, dict):
        if self.is_tensor_env:
            step_actions = actions if isinstance(actions, torch.Tensor) else torch.as_tensor(
                actions, dtype=torch.float32, device=self.device
            )
            next_obs, rewards, terminals, truncations, infos = self.envs.step(step_actions)
            next_obs_t = self._to_tensor(next_obs)
            rewards_t = self._to_tensor(rewards)
            terminals_t = self._to_tensor(terminals, dtype=None)
            truncations_t = self._to_tensor(truncations, dtype=None)
            done_indices = torch.nonzero(
                terminals_t.bool() | truncations_t.bool(), as_tuple=False
            ).flatten().tolist()
            for e in done_indices:
                if "reset_obs" in infos[e]:
                    infos[e]["reset_obs"] = self._to_tensor(infos[e]["reset_obs"])
            return next_obs_t, rewards_t, terminals_t, truncations_t, infos

        if isinstance(actions, torch.Tensor):
            actions_np = actions.detach().cpu().numpy()
        else:
            actions_np = actions
        next_obs, rewards, terminals, truncations, infos = self.envs.step(actions_np)
        for e in range(self.num_envs):
            if terminals[e] or truncations[e]:
                infos[e]["reset_obs"] = self._to_tensor(np.array(infos[e]["reset_obs"]))
        return (self._to_tensor(next_obs),
                self._to_tensor(rewards),
                self._to_tensor(terminals),
                self._to_tensor(truncations),
                infos)

    def render(self, *args, **kwargs):
        return self.envs.render(*args, **kwargs)

    def close(self):
        return self.envs.close()


class TensorMultiAgentEnvWrapper:
    def __init__(
            self,
            vec_envs: Union[DummyVecMultiAgentEnv, SubprocVecMultiAgentEnv],
            device: Union[torch.device, str] = torch.device("cpu")
    ):
        self.envs = vec_envs
        self.device = device

    def reset(self):
        # Convert numpy data to tensor data.
        return self.envs.reset()

    def step(self, actions):
        # Convert tensor data to numpy data, and then convert numpy data to tensor data.
        return self.envs.step(actions)
