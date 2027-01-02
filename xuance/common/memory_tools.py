import random
import numpy as np
from gymnasium import Space
from gymnasium.spaces import Discrete
from abc import ABC, abstractmethod
from typing import Optional, Union, Dict
from collections import deque
from xuance.common.common_tools import discount_cumsum
from xuance.common.segtree_tool import SumSegmentTree, MinSegmentTree
from xuance.environment.utils import space2shape


def create_memory(shape: Optional[Union[tuple, dict]],
                  n_envs: int,
                  n_size: int,
                  dtype: type = np.float32):
    """
    Create a numpy array for memory data.

    Args:
        shape: data shape.
        n_envs: number of parallel environments.
        n_size: length of data sequence for each environment.
        dtype: numpy data type.

    Returns:
        An empty memory space to store data. (initial: numpy.zeros())
    """
    if shape is None:
        return None
    elif isinstance(shape, dict):
        memory = {}
        for key, value in shape.items():
            if value is None:  # save an object type
                memory[key] = np.zeros([n_envs, n_size], dtype=object)
            else:
                memory[key] = np.zeros([n_envs, n_size] + list(value), dtype=dtype)
        return memory
    elif isinstance(shape, tuple):
        return np.zeros([n_envs, n_size] + list(shape), dtype)
    else:
        raise NotImplementedError


def store_element(data: Optional[Union[np.ndarray, dict, float]],
                  memory: Union[dict, np.ndarray],
                  ptr: int):
    """
    Insert a step of data into current memory.

    Args:
        data: target data that to be stored.
        memory: the memory where data will be stored.
        ptr: pointer to the location for the data.
    """
    if data is None:
        return
    elif isinstance(data, dict):
        for key, value in data.items():
            memory[key][:, ptr] = data[key]
    else:
        memory[:, ptr] = data


def sample_batch(memory: Optional[Union[np.ndarray, dict]],
                 index: Optional[Union[np.ndarray, tuple]]):
    """
    Sample a batch of data from the selected memory.

    Args:
        memory: memory that contains experience data.
        index: pointer to the location for the selected data.

    Returns:
        A batch of data.
    """
    if memory is None:
        return None
    elif isinstance(memory, dict):
        batch = {}
        for key, value in memory.items():
            batch[key] = value[index]
        return batch
    else:
        return memory[index]


def _slice_memory(memory: Optional[Union[np.ndarray, dict]],
                  end_idx: int,
                  axis: int = 1):
    """Return a deep-copied slice ``[0:end_idx]`` along ``axis`` for array or dict memory."""
    if memory is None:
        return None
    if isinstance(memory, dict):
        return {k: _slice_memory(v, end_idx, axis=axis) for k, v in memory.items()}
    slices = [slice(None)] * memory.ndim
    slices[axis] = slice(0, end_idx)
    return np.array(memory[tuple(slices)], copy=True)


def _copy_memory_slice(target: Optional[Union[np.ndarray, dict]],
                       src: Optional[Union[np.ndarray, dict]],
                       end_idx: int,
                       axis: int = 1):
    """Copy ``[0:end_idx]`` along ``axis`` from ``src`` into pre-allocated ``target``."""
    if end_idx <= 0 or target is None or src is None:
        return
    if isinstance(target, dict):
        if not isinstance(src, dict):
            raise ValueError("Expected dict source when copying into dict memory.")
        for key in target.keys():
            _copy_memory_slice(target[key], src.get(key), end_idx, axis=axis)
        return
    slices = [slice(None)] * target.ndim
    slices[axis] = slice(0, end_idx)
    target[tuple(slices)] = src[tuple(slices)]


class Buffer(ABC):
    """
    Basic buffer single-agent DRL algorithms.

    Args:
        observation_space: the space for observation data.
        action_space: the space for action data.
        auxiliary_info_shape: the shape for auxiliary data if needed.
    """

    def __init__(
            self,
            observation_space: Space,
            action_space: Space,
            auxiliary_info_shape: Optional[dict],
            num_envs: int,
            buffer_size: int
    ):
        assert buffer_size % num_envs == 0, "buffer_size must be divisible by the number of envs (parallels)"
        self.observation_space = observation_space
        self.action_space = action_space
        self.auxiliary_shape = auxiliary_info_shape
        # Pre-define the data that might be stored in replay buffer for training.
        self.observations: Optional[np.ndarray] = None
        self.next_observations: Optional[np.ndarray] = None
        self.actions: Optional[np.ndarray] = None
        self.auxiliary_infos: Optional[np.ndarray, dict] = None
        self.rewards: Optional[np.ndarray] = None
        self.terminals: Optional[np.ndarray] = None
        self.returns: Optional[np.ndarray] = None
        self.values: Optional[np.ndarray] = None
        self.n_envs = num_envs
        self.buffer_size = buffer_size
        self.n_size = self.buffer_size // self.n_envs
        self.advantages: Optional[np.ndarray] = None
        self.ptr = 0  # last data pointer
        self.size = 0  # current buffer size per environment.
        self.clear()
        self.allocate_memory()

    def clear(self):
        self.ptr, self.size = 0, 0

    @property
    def full(self):
        return self.size >= self.n_size

    @property
    def sample_count(self) -> int:
        """Total number of transitions currently stored in the buffer."""
        return int(self.size * self.n_envs)

    def can_sample(self, min_size: Optional[int] = None) -> bool:
        """Return whether the buffer contains enough transitions to sample a batch."""
        threshold = max(1, int(min_size if min_size is not None else getattr(self, "batch_size", 1)))
        return self.size > 0 and self.sample_count >= threshold

    @abstractmethod
    def allocate_memory(self, *args, **kwargs):
        raise NotImplementedError

    @abstractmethod
    def store(self, *args):
        raise NotImplementedError

    @abstractmethod
    def sample(self, *args):
        raise NotImplementedError

    def finish_path(self, *args):
        pass


class EpisodeBuffer:
    """
    Episode buffer for DRQN agent.
    """

    def __init__(self):
        self.obs = []
        self.action = []
        self.reward = []
        self.done = []

    def put(self, transition):
        self.obs.append(transition[0])
        self.action.append(transition[1])
        self.reward.append(transition[2])
        self.done.append(transition[3])

    def sample(self, lookup_step=None, idx=None) -> Dict[str, np.ndarray]:
        obs = np.array(self.obs)
        action = np.array(self.action)
        reward = np.array(self.reward)
        done = np.array(self.done)

        obs = obs[idx:idx + lookup_step + 1]
        action = action[idx:idx + lookup_step]
        reward = reward[idx:idx + lookup_step]
        done = done[idx:idx + lookup_step]

        return dict(obs=obs,
                    acts=action,
                    rews=reward,
                    done=done)

    def __len__(self) -> int:
        return len(self.action)


class DummyOnPolicyBuffer(Buffer):
    """
    Replay buffer for on-policy DRL algorithms.

    Args:
        observation_space: the observation space of the environment.
        action_space: the action space of the environment.
        auxiliary_shape: data shape of auxiliary information (if exists).
        n_envs: number of parallel environments.
        horizon_size: max length of steps to store for one environment.
        use_gae: if use GAE trick.
        use_advnorm: if use Advantage normalization trick.
        gamma: discount factor.
        gae_lam: gae lambda.
    """

    def __init__(self,
                 observation_space: Space,
                 action_space: Space,
                 auxiliary_shape: Optional[dict],
                 n_envs: int,
                 horizon_size: int,
                 use_gae: bool = True,
                 use_advnorm: bool = True,
                 gamma: float = 0.99,
                 gae_lam: float = 0.95):
        self.buffer_size = horizon_size * n_envs
        super(DummyOnPolicyBuffer, self).__init__(observation_space, action_space, auxiliary_shape, n_envs,
                                                  self.buffer_size)
        self.horizon_size = horizon_size
        self.n_size = self.horizon_size
        self.use_gae, self.use_advnorm = use_gae, use_advnorm
        self.gamma, self.gae_lam = gamma, gae_lam
        self.start_ids = np.zeros(self.n_envs, np.int64)
        self.clear()

    @property
    def full(self):
        return self.size >= self.n_size

    def allocate_memory(self):
        self.observations = create_memory(space2shape(self.observation_space), self.n_envs, self.n_size)
        self.actions = create_memory(space2shape(self.action_space), self.n_envs, self.n_size)
        self.rewards = create_memory((), self.n_envs, self.n_size)
        self.returns = create_memory((), self.n_envs, self.n_size)
        self.values = create_memory((), self.n_envs, self.n_size)
        self.dones = create_memory((), self.n_envs, self.n_size, dtype=np.bool_)
        self.final_values = create_memory((), self.n_envs, self.n_size)
        self.advantages = create_memory((), self.n_envs, self.n_size)
        self.auxiliary_infos = create_memory(self.auxiliary_shape, self.n_envs, self.n_size)

    def store(self, obs, acts, rews, value, dones, final_values, aux_info=None):
        store_element(obs, self.observations, self.ptr)
        store_element(acts, self.actions, self.ptr)
        store_element(rews, self.rewards, self.ptr)
        store_element(value, self.values, self.ptr)
        store_element(dones, self.dones, self.ptr)
        store_element(final_values, self.final_values, self.ptr)
        store_element(aux_info, self.auxiliary_infos, self.ptr)
        self.ptr = (self.ptr + 1) % self.n_size
        self.size = min(self.size + 1, self.n_size)

    def finish_rollout(self, last_values: np.ndarray):
        """
        Compute advantages and returns for all environments.

        last_values: [n_envs]
        """
        assert self.full

        next_values = np.concatenate([self.values[:, 1:], last_values[:, None]], axis=1)  # [N, T]

        # Normal transitions: V(s_{t+1})
        # Terminated transitions: 0
        # Truncated transitions: V(s_{t+1})
        bootstrap_values = np.where(self.dones, self.final_values, next_values)

        # Compute TD errors in parallel.
        deltas = self.rewards + self.gamma * bootstrap_values - self.values

        if self.use_gae:
            gae = np.zeros_like(last_values)

            # Only loop over the temporal dimension.
            for t in reversed(range(self.horizon_size)):
                gae = deltas[:, t] + self.gamma * self.gae_lam * np.where(self.dones[:, t], 0.0, gae)
                self.advantages[:, t] = gae
        else:
            self.advantages[:] = deltas

        self.returns[:] = self.advantages + self.values

    def sample(self, indexes):
        assert self.full, "Not enough transitions for on-policy buffer to random sample"

        env_choices, step_choices = divmod(indexes, self.n_size)

        samples_dict = {
            'obs': sample_batch(self.observations, tuple([env_choices, step_choices])),
            'actions': sample_batch(self.actions, tuple([env_choices, step_choices])),
            'returns': sample_batch(self.returns, tuple([env_choices, step_choices])),
            'values': sample_batch(self.values, tuple([env_choices, step_choices])),
            'aux_batch': sample_batch(self.auxiliary_infos, tuple([env_choices, step_choices])),
            'batch_size': len(indexes),
        }
        adv_batch = sample_batch(self.advantages, tuple([env_choices, step_choices]))
        if self.use_advnorm:
            adv_batch = (adv_batch - np.mean(adv_batch)) / (np.std(adv_batch) + 1e-8)
        samples_dict.update({
            'advantages': adv_batch
        })

        return samples_dict


class DummyOnPolicyBuffer_Atari(DummyOnPolicyBuffer):
    """
    Replay buffer for on-policy DRL algorithms and Atari tasks.

    Args:
        observation_space: the observation space of the environment.
        action_space: the action space of the environment.
        auxiliary_shape: data shape of auxiliary information (if exists).
        n_envs: number of parallel environments.
        horizon_size: max length of steps to store for one environment.
        use_gae: if use GAE trick.
        use_advnorm: if use Advantage normalization trick.
        gamma: discount factor.
        gae_lam: gae lambda.
    """

    def __init__(self,
                 observation_space: Space,
                 action_space: Space,
                 auxiliary_shape: Optional[dict],
                 n_envs: int,
                 horizon_size: int,
                 use_gae: bool = True,
                 use_advnorm: bool = True,
                 gamma: float = 0.99,
                 gae_lam: float = 0.95):
        super(DummyOnPolicyBuffer_Atari, self).__init__(observation_space, action_space, auxiliary_shape,
                                                        n_envs, horizon_size, use_gae, use_advnorm, gamma, gae_lam)

    def allocate_memory(self):
        self.observations = create_memory(space2shape(self.observation_space), self.n_envs, self.n_size, np.uint8)
        self.actions = create_memory(space2shape(self.action_space), self.n_envs, self.n_size)
        self.rewards = create_memory((), self.n_envs, self.n_size)
        self.returns = create_memory((), self.n_envs, self.n_size)
        self.values = create_memory((), self.n_envs, self.n_size)
        self.dones = create_memory((), self.n_envs, self.n_size, dtype=np.bool_)
        self.final_values = create_memory((), self.n_envs, self.n_size)
        self.advantages = create_memory((), self.n_envs, self.n_size)
        self.auxiliary_infos = create_memory(self.auxiliary_shape, self.n_envs, self.n_size)


class DummyOffPolicyBuffer(Buffer):
    """
    Replay buffer for off-policy DRL algorithms.

    Args:
        observation_space: the observation space of the environment.
        action_space: the action space of the environment.
        auxiliary_shape: data shape of auxiliary information (if exists).
        n_envs: number of parallel environments.
        buffer_size: the total size of the replay buffer.
        batch_size: size of transition data for a batch of sample.
    """

    def __init__(self,
                 observation_space: Space,
                 action_space: Space,
                 auxiliary_shape: Optional[dict],
                 n_envs: int,
                 buffer_size: int,
                 batch_size: int):
        super(DummyOffPolicyBuffer, self).__init__(observation_space, action_space, auxiliary_shape, n_envs,
                                                   buffer_size)
        self.batch_size = batch_size
        assert buffer_size % self.n_envs == 0, "buffer_size must be divisible by the number of envs (parallels)"
        self.n_size = buffer_size // self.n_envs

    def allocate_memory(self):
        self.observations = create_memory(space2shape(self.observation_space), self.n_envs, self.n_size)
        self.next_observations = create_memory(space2shape(self.observation_space), self.n_envs, self.n_size)
        self.actions = create_memory(space2shape(self.action_space), self.n_envs, self.n_size)
        self.auxiliary_infos = create_memory(self.auxiliary_shape, self.n_envs, self.n_size)
        self.rewards = create_memory((), self.n_envs, self.n_size)
        self.terminals = create_memory((), self.n_envs, self.n_size)

    def store(self, observations, actions, rewards, terminals, next_obs,
              final_indices=None, final_obs=None):
        store_element(observations, self.observations, self.ptr)
        store_element(actions, self.actions, self.ptr)
        store_element(rewards, self.rewards, self.ptr)
        store_element(terminals, self.terminals, self.ptr)
        store_element(next_obs, self.next_observations, self.ptr)

        # Restore pre-reset observations for completed episodes.
        if final_indices is not None:
            self.next_observations[final_indices, self.ptr] = final_obs

        self.ptr = (self.ptr + 1) % self.n_size
        self.size = min(self.size + 1, self.n_size)

    def sample(self, batch_size=None):
        bs = self.batch_size if batch_size is None else batch_size
        env_choices = np.random.choice(self.n_envs, bs)
        step_choices = np.random.choice(self.size, bs)

        samples_dict = {
            'obs': sample_batch(self.observations, tuple([env_choices, step_choices])),
            'actions': sample_batch(self.actions, tuple([env_choices, step_choices])),
            'obs_next': sample_batch(self.next_observations, tuple([env_choices, step_choices])),
            'rewards': sample_batch(self.rewards, tuple([env_choices, step_choices])),
            'terminals': sample_batch(self.terminals, tuple([env_choices, step_choices])),
            'batch_size': bs,
        }
        return samples_dict

    def state_dict(self) -> dict:
        """Serialize valid replay buffer contents and metadata."""
        return {
            "buffer_type": type(self).__name__,
            "n_envs": int(self.n_envs),
            "buffer_size": int(self.buffer_size),
            "n_size": int(self.n_size),
            "ptr": int(self.ptr),
            "size": int(self.size),
            "observations": _slice_memory(self.observations, self.size, axis=1),
            "next_observations": _slice_memory(self.next_observations, self.size, axis=1),
            "actions": _slice_memory(self.actions, self.size, axis=1),
            "rewards": _slice_memory(self.rewards, self.size, axis=1),
            "terminals": _slice_memory(self.terminals, self.size, axis=1),
            "auxiliary_infos": _slice_memory(self.auxiliary_infos, self.size, axis=1),
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore replay buffer contents from a dictionary returned by ``state_dict``."""
        saved_n_envs = int(state["n_envs"])
        saved_size = int(state["size"])
        if saved_n_envs != self.n_envs:
            raise ValueError(f"Replay buffer n_envs mismatch: expected {self.n_envs}, got {saved_n_envs}.")
        if saved_size < 0 or saved_size > self.n_size:
            raise ValueError(f"Replay buffer size {saved_size} exceeds capacity n_size={self.n_size}.")

        self.clear()
        self.ptr = int(state["ptr"]) % self.n_size
        self.size = saved_size
        _copy_memory_slice(self.observations, state.get("observations"), saved_size, axis=1)
        _copy_memory_slice(self.next_observations, state.get("next_observations"), saved_size, axis=1)
        _copy_memory_slice(self.actions, state.get("actions"), saved_size, axis=1)
        _copy_memory_slice(self.rewards, state.get("rewards"), saved_size, axis=1)
        _copy_memory_slice(self.terminals, state.get("terminals"), saved_size, axis=1)
        _copy_memory_slice(self.auxiliary_infos, state.get("auxiliary_infos"), saved_size, axis=1)


class RecurrentOffPolicyBuffer(Buffer):
    """
    Replay buffer for recurrent off-policy algorithms.

    Args:
        observation_space: the observation space of the environment.
        action_space: the action space of the environment.
        auxiliary_shape: data shape of auxiliary information (if exists).
        n_envs: number of parallel environments.
        buffer_size: the size of replay buffer that stores episodes of data.
        batch_size: batch size of transition data for a sample.
        episode_length: data length for an episode.
        lookup_length: the length of history data.
    """

    def __init__(self,
                 observation_space: Space,
                 action_space: Space,
                 auxiliary_shape: Optional[dict],
                 n_envs: int,
                 buffer_size: int,
                 batch_size: int,
                 episode_length: int,
                 lookup_length: int):
        self.batch_size = batch_size
        self.episode_length = episode_length
        self.lookup_length = lookup_length

        if self.lookup_length < 1 or batch_size < 1:
            raise ValueError("lookup_length and batch_size must be positive.")

        super(RecurrentOffPolicyBuffer, self).__init__(
            observation_space, action_space, auxiliary_shape, n_envs, buffer_size
        )

        if self.n_size < batch_size:
            raise ValueError("Episode capacity must be at least batch_size.")

    def allocate_memory(self, *args):
        self.memory = deque(maxlen=self.n_size)
        self.env_ids = np.arange(self.n_envs)
        self.steps = np.zeros(self.n_envs, dtype=np.int64)

        self.pending = {}

    def clear(self):
        """Clear completed and unfinished episodes."""
        super().clear()

        if hasattr(self, "memory"):
            self.memory.clear()
            self.steps.fill(0)

    @property
    def sample_count(self) -> int:
        return len(self.memory)

    def _reserve(self, observations):
        """Dynamically expand temporary episode storage."""
        required = int(self.steps.max()) + 1

        if self.pending and required <= self.pending["action"].shape[1]:
            return

        capacity = max(self.lookup_length, 2 * (required - 1))

        n = self.n_envs
        obs_shape = observations.shape[1:]

        arrays = {
            "obs": np.empty((n, capacity + 1, *obs_shape), dtype=observations.dtype),
            "action": np.empty((n, capacity), dtype=np.int64),
            "reward": np.empty((n, capacity), dtype=np.float32),
            "done": np.empty((n, capacity), dtype=np.bool_),
        }

        for key, old in self.pending.items():
            arrays[key][:, :old.shape[1]] = old

        self.pending = arrays

    def _append(self, episode: EpisodeBuffer):
        """Append a complete episode into replay memory."""
        self.memory.append(episode)
        self.ptr = (self.ptr + 1) % self.n_size
        self.size = len(self.memory)

    def store(self, observations, actions, rewards, terminals, next_obs,
              final_indices=None, final_obs=None):
        """Store a batch of transitions from vectorized environments."""

        # Compatibility with existing episode-based callers.
        if isinstance(observations, EpisodeBuffer):
            self._append(observations)
            return

        ids = None if final_indices is None else np.asarray(final_indices, dtype=np.int64).reshape(-1)

        if ids is not None and ids.size:
            if final_obs is None or len(final_obs) != ids.size:
                raise ValueError("Expected one final observation per finished environment.")

        self._reserve(observations)

        # Store transitions for all environments simultaneously.
        pos = (self.env_ids, self.steps)

        self.pending["obs"][pos] = observations
        self.pending["action"][pos] = actions
        self.pending["reward"][pos] = rewards
        self.pending["done"][pos] = terminals

        self.steps += 1

        if ids is None or not ids.size:
            return

        # Store the final observations before autoreset.
        self.pending["obs"][ids, self.steps[ids]] = final_obs

        # Commit complete episodes.
        for i in ids:
            t = self.steps[i]

            episode = EpisodeBuffer()

            episode.obs = self.pending["obs"][i, :t + 1].copy()
            episode.action = self.pending["action"][i, :t].copy()
            episode.reward = self.pending["reward"][i, :t].copy()
            episode.done = self.pending["done"][i, :t].copy()

            self._append(episode)

        # Reset episode pointers.
        self.steps[ids] = 0

    def sample(self):
        """Sample continuous sequences from completed episodes."""

        if not self.can_sample():
            raise RuntimeError("Not enough completed episodes.")

        episodes = random.choices(self.memory, k=self.batch_size)

        seq_length = min(self.lookup_length, min(map(len, episodes)))

        starts = [random.randrange(len(ep) - seq_length + 1) for ep in episodes]

        def stack(field, extra=0):
            return np.stack([getattr(ep, field)[start: start + seq_length + extra]
                             for ep, start in zip(episodes, starts)])

        return {
            "obs": stack("obs", extra=1),
            "actions": stack("action"),
            "rewards": stack("reward"),
            "terminals": stack("done"),
            "batch_size": self.batch_size
        }

    def state_dict(self) -> dict:
        """Serialize episode buffer deque and metadata."""
        return {
            "buffer_type": type(self).__name__,
            "n_envs": int(self.n_envs),
            "buffer_size": int(self.buffer_size),
            "n_size": int(self.n_size),
            "ptr": int(self.ptr),
            "size": int(self.size),
            "episode_length": int(self.episode_length),
            "lookup_length": int(self.lookup_length),
            "episodes": [
                {
                    "obs": list(ep.obs),
                    "action": list(ep.action),
                    "reward": list(ep.reward),
                    "done": list(ep.done),
                }
                for ep in self.memory
            ],
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore episode buffer deque from a dictionary returned by ``state_dict``."""
        episodes = state.get("episodes", [])
        if len(episodes) > self.n_size:
            raise ValueError(f"Episode buffer length {len(episodes)} exceeds n_size={self.n_size}.")
        self.clear()
        for ep_data in episodes:
            ep = EpisodeBuffer()
            ep.obs = list(ep_data["obs"])
            ep.action = list(ep_data["action"])
            ep.reward = list(ep_data["reward"])
            ep.done = list(ep_data["done"])
            self.memory.append(ep)
        self.ptr = int(state["ptr"]) % self.n_size
        self.size = min(int(state["size"]), len(self.memory))


class PerOffPolicyBuffer(Buffer):
    """
    Prioritized Replay Buffer.

    Args:
        observation_space: the observation space of the environment.
        action_space: the action space of the environment.
        auxiliary_shape: data shape of auxiliary information (if exists).
        n_envs: number of parallel environments.
        buffer_size: the total size of the replay buffer.
        batch_size: batch size of transition data for a sample.
        alpha: prioritized factor.
    """

    def __init__(self,
                 observation_space: Space,
                 action_space: Space,
                 auxiliary_shape: Optional[dict],
                 n_envs: int,
                 buffer_size: int,
                 batch_size: int,
                 alpha: float = 0.6):
        super(PerOffPolicyBuffer, self).__init__(observation_space, action_space, auxiliary_shape, n_envs, buffer_size)
        self.batch_size = batch_size
        assert buffer_size % self.n_envs == 0, "buffer_size must be divisible by the number of envs (parallels)"
        self.n_size = buffer_size // self.n_envs
        self.observations = create_memory(space2shape(self.observation_space), self.n_envs, self.n_size)
        self.next_observations = create_memory(space2shape(self.observation_space), self.n_envs, self.n_size)
        self.actions = create_memory(space2shape(self.action_space), self.n_envs, self.n_size)
        self.rewards = create_memory((), self.n_envs, self.n_size)
        self.terminals = create_memory((), self.n_envs, self.n_size)

        self._alpha = alpha

        # set segment tree size
        it_capacity = 1
        while it_capacity < self.n_size:
            it_capacity *= 2

        # init segment tree
        self._it_sum = []
        self._it_min = []
        for _ in range(n_envs):
            self._it_sum.append(SumSegmentTree(it_capacity))
            self._it_min.append(MinSegmentTree(it_capacity))
        self._max_priority = np.ones((n_envs))

    def _sample_proportional(self, env_idx, batch_size):
        res = []
        p_total = self._it_sum[env_idx].sum(0, self.size)
        every_range_len = p_total / batch_size
        for i in range(batch_size):
            mass = random.random() * every_range_len + i * every_range_len
            idx = self._it_sum[env_idx].find_prefixsum_idx(mass)
            # A draw in the last stratum can round up to p_total.
            res.append(min(int(idx), self.size - 1))
        return res

    def clear(self):
        self.observations = create_memory(space2shape(self.observation_space), self.n_envs, self.n_size)
        self.next_observations = create_memory(space2shape(self.observation_space), self.n_envs, self.n_size)
        self.actions = create_memory(space2shape(self.action_space), self.n_envs, self.n_size)
        self.rewards = create_memory((), self.n_envs, self.n_size)
        self.terminals = create_memory((), self.n_envs, self.n_size)
        self._it_sum = []
        self._it_min = []

    def store(self, obs, acts, rews, terminals, next_obs):
        store_element(obs, self.observations, self.ptr)
        store_element(acts, self.actions, self.ptr)
        store_element(rews, self.rewards, self.ptr)
        store_element(terminals, self.terminals, self.ptr)
        store_element(next_obs, self.next_observations, self.ptr)

        # prioritized process
        for i in range(self.n_envs):
            self._it_sum[i][self.ptr] = self._max_priority[i] ** self._alpha
            self._it_min[i][self.ptr] = self._max_priority[i] ** self._alpha

        self.ptr = (self.ptr + 1) % self.n_size
        self.size = min(self.size + 1, self.n_size)

    def sample(self, beta):
        env_choices = np.array(range(self.n_envs)).repeat(int(self.batch_size / self.n_envs))
        step_choices = np.zeros((self.n_envs, int(self.batch_size / self.n_envs)))
        weights = np.zeros((self.n_envs, int(self.batch_size / self.n_envs)))

        assert beta > 0

        for i in range(self.n_envs):
            idxes = self._sample_proportional(i, int(self.batch_size / self.n_envs))

            # Normalizing (N * P(i)) ** -beta cancels N and the total priority.
            min_priority = self._it_min[i].min(0, self.size)
            step_choices[i] = idxes
            weights[i] = [(min_priority / self._it_sum[i][idx]) ** beta for idx in idxes]
        step_choices = step_choices.astype(np.int64)

        samples_dict = {
            'obs': sample_batch(self.observations, tuple([env_choices, step_choices.flatten()])),
            'actions': sample_batch(self.actions, tuple([env_choices, step_choices.flatten()])),
            'obs_next': sample_batch(self.next_observations, tuple([env_choices, step_choices.flatten()])),
            'rewards': sample_batch(self.rewards, tuple([env_choices, step_choices.flatten()])),
            'terminals': sample_batch(self.terminals, tuple([env_choices, step_choices.flatten()])),
            'weights': weights,
            'step_choices': step_choices,
            'batch_size': self.batch_size,
        }

        # return tuple(list(encoded_sample) + [weights, idxes])
        return samples_dict

    def update_priorities(self, idxes, priorities):
        priorities = priorities.reshape((self.n_envs, int(self.batch_size / self.n_envs)))
        for i in range(self.n_envs):
            for idx, priority in zip(idxes[i], priorities[i]):
                if priority == 0:
                    priority += 1e-8
                assert 0 <= idx < self.size
                self._it_sum[i][idx] = priority ** self._alpha
                self._it_min[i][idx] = priority ** self._alpha

                self._max_priority[i] = max(self._max_priority[i], priority)

    def can_sample(self, min_size: Optional[int] = None) -> bool:
        threshold = max(1, int(min_size if min_size is not None else self.batch_size))
        return self.size >= 2 and self.sample_count >= threshold

    def state_dict(self) -> dict:
        """Serialize prioritized replay buffer data and segment-tree leaf priorities."""
        leaf_priorities = [
            np.array([self._it_sum[i][j] for j in range(self.size)], dtype=np.float64)
            for i in range(self.n_envs)
        ]
        return {
            "buffer_type": type(self).__name__,
            "n_envs": int(self.n_envs),
            "buffer_size": int(self.buffer_size),
            "n_size": int(self.n_size),
            "ptr": int(self.ptr),
            "size": int(self.size),
            "_alpha": float(self._alpha),
            "_max_priority": np.array(self._max_priority, copy=True),
            "observations": _slice_memory(self.observations, self.size, axis=1),
            "next_observations": _slice_memory(self.next_observations, self.size, axis=1),
            "actions": _slice_memory(self.actions, self.size, axis=1),
            "rewards": _slice_memory(self.rewards, self.size, axis=1),
            "terminals": _slice_memory(self.terminals, self.size, axis=1),
            "leaf_priorities": leaf_priorities,
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore prioritized replay buffer data and segment-tree priorities."""
        saved_n_envs = int(state["n_envs"])
        saved_size = int(state["size"])
        if saved_n_envs != self.n_envs:
            raise ValueError(f"PER buffer n_envs mismatch: expected {self.n_envs}, got {saved_n_envs}.")
        if saved_size < 0 or saved_size > self.n_size:
            raise ValueError(f"PER buffer size {saved_size} exceeds capacity n_size={self.n_size}.")

        self.observations = create_memory(space2shape(self.observation_space), self.n_envs, self.n_size)
        self.next_observations = create_memory(space2shape(self.observation_space), self.n_envs, self.n_size)
        self.actions = create_memory(space2shape(self.action_space), self.n_envs, self.n_size)
        self.rewards = create_memory((), self.n_envs, self.n_size)
        self.terminals = create_memory((), self.n_envs, self.n_size)

        it_capacity = 1
        while it_capacity < self.n_size:
            it_capacity *= 2
        self._it_sum = [SumSegmentTree(it_capacity) for _ in range(self.n_envs)]
        self._it_min = [MinSegmentTree(it_capacity) for _ in range(self.n_envs)]

        self._alpha = float(state.get("_alpha", self._alpha))
        self._max_priority = np.array(state.get("_max_priority", np.ones((self.n_envs,))), copy=True)
        self.ptr = int(state["ptr"]) % self.n_size
        self.size = saved_size

        _copy_memory_slice(self.observations, state.get("observations"), saved_size, axis=1)
        _copy_memory_slice(self.next_observations, state.get("next_observations"), saved_size, axis=1)
        _copy_memory_slice(self.actions, state.get("actions"), saved_size, axis=1)
        _copy_memory_slice(self.rewards, state.get("rewards"), saved_size, axis=1)
        _copy_memory_slice(self.terminals, state.get("terminals"), saved_size, axis=1)

        leaf_priorities = state.get("leaf_priorities", [])
        for i in range(min(self.n_envs, len(leaf_priorities))):
            for j, p_alpha in enumerate(leaf_priorities[i][:saved_size]):
                p_val = float(p_alpha)
                self._it_sum[i][j] = p_val
                self._it_min[i][j] = p_val


def _create_flat_memory(shape: Optional[Union[tuple, dict]],
                        capacity: int,
                        dtype: type = np.float32):
    """Create a flat replay buffer array (or dict of arrays) indexed by ``[capacity, ...]``."""
    if shape is None:
        return None
    if isinstance(shape, dict):
        memory = {}
        for key, value in shape.items():
            if value is None:
                memory[key] = np.zeros([capacity], dtype=object)
            else:
                memory[key] = np.zeros([capacity] + list(value), dtype=dtype)
        return memory
    if isinstance(shape, tuple):
        return np.zeros([capacity] + list(shape), dtype=dtype)
    raise NotImplementedError


def _store_flat_element(data: Optional[Union[np.ndarray, dict, float, int]],
                        memory: Union[dict, np.ndarray],
                        ptr: int):
    """Store a single transition element at flat index ``ptr``."""
    if data is None:
        return
    if isinstance(data, dict):
        for key in memory.keys():
            memory[key][ptr] = data[key]
    else:
        memory[ptr] = data


class PerNStepOffPolicyBuffer(Buffer):
    """Prioritized Experience Replay buffer with per-environment n-step return accumulation.

    Args:
        observation_space: the space for observation data.
        action_space: the space for action data.
        auxiliary_shape: data shape of auxiliary information (if exists).
        n_envs: number of parallel environments.
        buffer_size: total capacity of the replay buffer.
        batch_size: mini-batch size for sampling.
        alpha: prioritization exponent in ``[0, 1]``.
        n_step: n-step return horizon (>= 1).
        gamma: discount factor for n-step return calculation.
        priority_eps: small positive constant added to priorities to avoid zero probability.
    """

    _obs_dtype = np.float32

    def __init__(self,
                 observation_space: Space,
                 action_space: Space,
                 auxiliary_shape: Optional[dict],
                 n_envs: int,
                 buffer_size: int,
                 batch_size: int,
                 alpha: float = 0.5,
                 n_step: int = 3,
                 gamma: float = 0.99,
                 priority_eps: float = 1e-6):
        assert n_step >= 1, "n_step must be >= 1"
        assert alpha >= 0.0, "alpha must be >= 0.0"
        assert priority_eps > 0.0, "priority_eps must be > 0.0"
        assert batch_size >= 1, "batch_size must be >= 1"

        self.batch_size = int(batch_size)
        self._alpha = float(alpha)
        self.n_step = int(n_step)
        self.gamma = float(gamma)
        self._priority_eps = float(priority_eps)
        self._act_dtype = np.int64 if isinstance(action_space, Discrete) else np.float32

        it_capacity = 1
        while it_capacity < buffer_size:
            it_capacity *= 2
        self._it_capacity = it_capacity

        super(PerNStepOffPolicyBuffer, self).__init__(
            observation_space, action_space, auxiliary_shape, n_envs, buffer_size
        )

    @property
    def full(self):
        return self.size >= self.buffer_size

    @property
    def sample_count(self) -> int:
        return int(self.size)

    def can_sample(self, min_size: Optional[int] = None) -> bool:
        threshold = max(1, int(min_size if min_size is not None else self.batch_size))
        return self.size >= threshold

    def _reset_replay_state(self):
        self._max_priority = 1.0

        self._it_sum = SumSegmentTree(self._it_capacity)
        self._it_min = MinSegmentTree(self._it_capacity)

        self._n_step_buffers = [deque() for _ in range(self.n_envs)]

    def clear(self):
        super().clear()

        if hasattr(self, "_n_step_buffers"):
            self._reset_replay_state()

    def allocate_memory(self):
        obs_shape = space2shape(self.observation_space)
        act_shape = space2shape(self.action_space)

        self.observations = _create_flat_memory(obs_shape, self.buffer_size, self._obs_dtype)
        self.next_observations = _create_flat_memory(obs_shape, self.buffer_size, self._obs_dtype)
        self.actions = _create_flat_memory(act_shape, self.buffer_size, self._act_dtype)
        self.rewards = np.zeros((self.buffer_size,), dtype=np.float32)
        self.terminals = np.zeros((self.buffer_size,), dtype=np.float32)
        self.discounts = np.zeros((self.buffer_size,), dtype=np.float32)
        self._reset_replay_state()

    @staticmethod
    def _extract_env_obs(obs, env_idx: int):
        if isinstance(obs, dict):
            return {k: np.array(v[env_idx], copy=True) for k, v in obs.items()}
        return np.array(obs[env_idx], copy=True)

    def _push_n_step_transition(self, buf: deque):
        rew_n = 0.0
        discount = 1.0
        for _, _, r, term, _ in buf:
            rew_n += discount * r
            discount *= self.gamma
            if term:
                break

        obs_0, act_0 = buf[0][0], buf[0][1]
        _, _, _, last_term, next_obs_n = buf[-1]

        _store_flat_element(obs_0, self.observations, self.ptr)
        _store_flat_element(act_0, self.actions, self.ptr)
        self.rewards[self.ptr] = rew_n
        self.terminals[self.ptr] = float(last_term)
        _store_flat_element(next_obs_n, self.next_observations, self.ptr)
        self.discounts[self.ptr] = discount

        priority = self._max_priority ** self._alpha
        self._it_sum[self.ptr] = priority
        self._it_min[self.ptr] = priority

        self.ptr = (self.ptr + 1) % self.buffer_size
        self.size = min(self.size + 1, self.buffer_size)

    def store(self, obs, acts, rews, terminals, next_obs, truncations=None,
              *, final_indices=None, final_obs=None):
        """Store a vectorized step into the n-step replay buffer."""

        # Map environment indices to compact final observations.
        final_rows = {}

        if final_indices is not None and len(final_indices):
            if final_obs is None:
                raise ValueError("final_obs is required when final_indices is nonempty.")
            final_rows = {int(env): row for row, env in enumerate(final_indices)}

        for i, queue in enumerate(self._n_step_buffers):
            terminal = bool(terminals[i])
            row = final_rows.get(i)
            ended = (terminal or (row is not None) or (truncations is not None and truncations[i]))

            # Recover the observation before autoreset.
            if row is not None:
                successor = self._extract_env_obs(final_obs, row)
            else:
                successor = self._extract_env_obs(next_obs, i)

            queue.append(
                (self._extract_env_obs(obs, i), np.array(acts[i], copy=True), float(rews[i]), terminal, successor)
            )

            # Emit n-step transitions and flush episode tails.
            while queue and (ended or len(queue) >= self.n_step):
                self._push_n_step_transition(queue)
                queue.popleft()

    def sample(self, beta: float = 0.4, batch_size: Optional[int] = None) -> dict:
        bs = self.batch_size if batch_size is None else int(batch_size)
        assert self.size > 0, "Cannot sample from an empty replay buffer"
        assert beta >= 0.0, "beta must be >= 0.0"

        p_total = self._it_sum.sum(0, self.size)
        segment = p_total / bs
        indices = np.empty(bs, dtype=np.int64)
        for i in range(bs):
            mass = min((i + random.random()) * segment, p_total * (1.0 - 1e-12))
            idx = int(self._it_sum.find_prefixsum_idx(mass))
            indices[i] = min(idx, self.size - 1)

        p_min = self._it_min.min(0, self.size) / p_total
        max_weight = (p_min * self.size) ** (-beta)
        weights = np.empty(bs, dtype=np.float32)
        for i, idx in enumerate(indices):
            p_sample = self._it_sum[int(idx)] / p_total
            weights[i] = ((p_sample * self.size) ** (-beta)) / max_weight

        return {
            'obs': sample_batch(self.observations, indices),
            'actions': sample_batch(self.actions, indices),
            'obs_next': sample_batch(self.next_observations, indices),
            'rewards': self.rewards[indices],
            'terminals': self.terminals[indices],
            'discounts': self.discounts[indices],
            'weights': weights,
            'indices': indices,
            'batch_size': bs,
        }

    def update_priorities(self, indices, priorities):
        for idx, priority in zip(indices, priorities):
            idx_int = int(idx)
            assert 0 <= idx_int < self.size
            p = max(float(priority), 0.0) + self._priority_eps
            p_alpha = p ** self._alpha
            self._it_sum[idx_int] = p_alpha
            self._it_min[idx_int] = p_alpha
            self._max_priority = max(self._max_priority, p)

    def state_dict(self) -> dict:
        """Serialize n-step prioritized replay buffer data, segment tree, and pending n-step queues."""
        leaf_priorities = np.array([self._it_sum[j] for j in range(self.size)], dtype=np.float64)
        return {
            "buffer_type": type(self).__name__,
            "n_envs": int(self.n_envs),
            "buffer_size": int(self.buffer_size),
            "ptr": int(self.ptr),
            "size": int(self.size),
            "_alpha": float(self._alpha),
            "n_step": int(self.n_step),
            "gamma": float(self.gamma),
            "_priority_eps": float(self._priority_eps),
            "_max_priority": float(self._max_priority),
            "observations": _slice_memory(self.observations, self.size, axis=0),
            "next_observations": _slice_memory(self.next_observations, self.size, axis=0),
            "actions": _slice_memory(self.actions, self.size, axis=0),
            "rewards": _slice_memory(self.rewards, self.size, axis=0),
            "terminals": _slice_memory(self.terminals, self.size, axis=0),
            "discounts": _slice_memory(self.discounts, self.size, axis=0),
            "leaf_priorities": leaf_priorities,
            "_n_step_buffers": [list(buf) for buf in self._n_step_buffers],
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore n-step prioritized replay buffer data, segment tree, and pending n-step queues."""
        saved_n_envs = int(state["n_envs"])
        saved_size = int(state["size"])
        if saved_n_envs != self.n_envs:
            raise ValueError(f"PerNStep buffer n_envs mismatch: expected {self.n_envs}, got {saved_n_envs}.")
        if saved_size < 0 or saved_size > self.buffer_size:
            raise ValueError(f"PerNStep buffer size {saved_size} exceeds buffer_size={self.buffer_size}.")

        self.clear()
        self.ptr = int(state["ptr"]) % self.buffer_size
        self.size = saved_size
        self._max_priority = float(state.get("_max_priority", 1.0))

        _copy_memory_slice(self.observations, state.get("observations"), saved_size, axis=0)
        _copy_memory_slice(self.next_observations, state.get("next_observations"), saved_size, axis=0)
        _copy_memory_slice(self.actions, state.get("actions"), saved_size, axis=0)
        _copy_memory_slice(self.rewards, state.get("rewards"), saved_size, axis=0)
        _copy_memory_slice(self.terminals, state.get("terminals"), saved_size, axis=0)
        _copy_memory_slice(self.discounts, state.get("discounts"), saved_size, axis=0)

        leaf_priorities = state.get("leaf_priorities", [])
        for j, p_alpha in enumerate(leaf_priorities[:saved_size]):
            p_val = float(p_alpha)
            self._it_sum[j] = p_val
            self._it_min[j] = p_val

        saved_n_step = state.get("_n_step_buffers")
        if saved_n_step is not None:
            self._n_step_buffers = [deque(buf) for buf in saved_n_step[:self.n_envs]]
            while len(self._n_step_buffers) < self.n_envs:
                self._n_step_buffers.append(deque())


class PerNStepOffPolicyBuffer_Atari(PerNStepOffPolicyBuffer):
    """Prioritized n-step replay buffer storing uint8 observations for Atari tasks."""

    _obs_dtype = np.uint8


class DummyOffPolicyBuffer_Atari(DummyOffPolicyBuffer):
    """
    Replay buffer for off-policy DRL algorithms and Atari tasks.

    Args:
        observation_space: the observation space of the environment.
        action_space: the action space of the environment.
        auxiliary_shape: data shape of auxiliary information (if exists).
        n_envs: number of parallel environments.
        buffer_size: the total size of the replay buffer.
        batch_size: batch size of transition data for a sample.
    """

    def __init__(self,
                 observation_space: Space,
                 action_space: Space,
                 auxiliary_shape: Optional[dict],
                 n_envs: int,
                 buffer_size: int,
                 batch_size: int):
        super(DummyOffPolicyBuffer_Atari, self).__init__(observation_space, action_space, auxiliary_shape,
                                                         n_envs, buffer_size, batch_size)

    def clear(self):
        self.observations = create_memory(space2shape(self.observation_space), self.n_envs, self.n_size, np.uint8)
        self.next_observations = create_memory(space2shape(self.observation_space), self.n_envs, self.n_size, np.uint8)
        self.actions = create_memory(space2shape(self.action_space), self.n_envs, self.n_size)
        self.auxiliary_infos = create_memory(self.auxiliary_shape, self.n_envs, self.n_size)
        self.rewards = create_memory((), self.n_envs, self.n_size)
        self.terminals = create_memory((), self.n_envs, self.n_size)


class SequentialReplayBuffer(Buffer):
    """
    Sequential Replay buffer for Dreamerv3

    Args:
        observation_space: the observation space of the environment.
        action_space: the action space of the environment.
        auxiliary_shape: data shape of auxiliary information (if exists).
        n_envs: number of parallel environments.
        buffer_size: the total size of the replay buffer.
        batch_size: size of transition data for a batch of sample.
    """

    def __init__(self,
                 observation_space: Space,
                 action_space: Space,
                 auxiliary_shape: Optional[dict],
                 n_envs: int,
                 buffer_size: int,
                 batch_size: int):
        super(SequentialReplayBuffer, self).__init__(observation_space, action_space, auxiliary_shape)
        self.batch_size = batch_size
        assert buffer_size % self.n_envs == 0, "buffer_size must be divisible by the number of envs (parallels)"
        self.n_size = buffer_size // self.n_envs
        self.obs = create_memory(space2shape(self.observation_space), self.n_envs, self.n_size)
        self.acts = create_memory(space2shape(self.action_space), self.n_envs, self.n_size)
        self.rews = create_memory((), self.n_envs, self.n_size)
        self.terms = create_memory((), self.n_envs, self.n_size)
        self.truncs = create_memory((), self.n_envs, self.n_size)
        self.is_first = create_memory((), self.n_envs, self.n_size)

    def clear(self):
        self.obs = create_memory(space2shape(self.observation_space), self.n_envs, self.n_size)
        self.acts = create_memory(space2shape(self.action_space), self.n_envs, self.n_size)
        self.rews = create_memory((), self.n_envs, self.n_size)
        self.terms = create_memory((), self.n_envs, self.n_size)
        self.truncs = create_memory((), self.n_envs, self.n_size)
        self.is_first = create_memory((), self.n_envs, self.n_size)

    def store(self, obs, acts, rews, terms, truncs, is_first):
        """

        Args:
            all arguments are numpy arrays, shape: [envs, ~] if ~ != 1 else [envs, ]

        Returns:

        """
        store_element(obs, self.obs, self.ptr)
        store_element(acts, self.acts, self.ptr)
        store_element(rews, self.rews, self.ptr)
        store_element(terms, self.terms, self.ptr)
        store_element(truncs, self.truncs, self.ptr)
        store_element(is_first, self.is_first, self.ptr)
        self.ptr = (self.ptr + 1) % self.n_size
        self.size = min(self.size + 1, self.n_size)

    def sample(self, seq_len: int):
        """
        Sample elements from the replay buffer in a sequential manner, without considering the episode boundaries.
        Args:
            seq_len (int)
        Returns:
            Dict[str, np.ndarray]: the sampled dictionary with a shape of
            [envs, sequence_length, batch_size, ...].
        """
        # [self.ptr, (self.ptr + sequence_length) % self.n_size)
        # make sure there are more than seq_len of data stored
        assert self.size - seq_len >= 0
        first_range_end = self.ptr - seq_len + 1
        indices = np.arange(0, first_range_end)
        if self.size == self.n_size:
            second_range_end = self.ptr + seq_len if first_range_end <= 0 else self.n_size
            indices = np.concatenate([
                indices,
                np.arange(self.ptr, second_range_end)
            ])
        li = []
        for _ in range(self.n_envs):
            start = np.random.choice(indices, size=self.batch_size).reshape(-1, 1)  # (batch, 1)
            seq_arange = np.arange(seq_len, dtype=np.intp).reshape(1, -1)  # (1, seq)
            idxes = (start + seq_arange) % self.n_size  # (batch, seq)
            li.append(np.swapaxes(idxes, 0, 1))  # (seq, batch)
        idxes = np.stack(li)  # (envs, seq, batch)
        envs = np.broadcast_to(np.arange(self.n_envs)[:, None, None], idxes.shape)  # (env, seq, batch)
        envs, idxes = envs.ravel(), idxes.ravel()
        samples_dict = {  # (envs, seq, batch, ~)
            'obs': self.obs[envs, idxes].reshape(self.n_envs, seq_len, self.batch_size,
                                                 *space2shape(self.observation_space)),
            'acts': self.acts[envs, idxes].reshape(self.n_envs, seq_len, self.batch_size,
                                                   *space2shape(self.action_space)),
            'rews': self.rews[envs, idxes].reshape(self.n_envs, seq_len, self.batch_size, 1),
            'terms': self.terms[envs, idxes].reshape(self.n_envs, seq_len, self.batch_size, 1),
            'truncs': self.truncs[envs, idxes].reshape(self.n_envs, seq_len, self.batch_size, 1),
            'is_first': self.is_first[envs, idxes].reshape(self.n_envs, seq_len, self.batch_size, 1),
        }
        return samples_dict
