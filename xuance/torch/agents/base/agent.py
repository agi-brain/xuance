import os
import random
import torch
import wandb
import socket
import xuance
import numpy as np
import torch.distributed as dist
from abc import ABC, abstractmethod
from pathlib import Path
from argparse import Namespace
from typing import Optional, Any
from gymnasium.spaces import Dict, Space
from xuance.common import get_time_string, create_directory, RunningMeanStd, EPS, BaseCallback
from xuance.environment import DummyVecEnv, SubprocVecEnv, space2shape

from torch.utils.tensorboard import SummaryWriter
from torch.distributed import destroy_process_group
from xuance.torch import REGISTRY_Representation, REGISTRY_Learners, Module
from xuance.torch.learners.base.drl_learner import _torch_map_location, _restore_torch_rng_states
from xuance.torch.utils import (NormalizeFunctions, InitializeFunctions, ActivationFunctions,
                                init_distributed_mode, set_seed,
                                set_device,
                                TensorEnvWrapper, TensorRunningMeanStd)


def _to_numpy_stat(val):
    """Convert a scalar, numpy array, tensor, or dict of stats into CPU numpy/python form."""
    if isinstance(val, dict):
        return {k: _to_numpy_stat(v) for k, v in val.items()}
    if isinstance(val, torch.Tensor):
        return val.detach().cpu().numpy().copy()
    if isinstance(val, np.ndarray):
        return np.array(val, copy=True)
    return float(val)


def _serialize_rms(rms) -> Optional[dict]:
    """Serialize ``RunningMeanStd`` or ``TensorRunningMeanStd`` statistics."""
    if rms is None:
        return None
    return {
        "count": _to_numpy_stat(rms.count),
        "mean": _to_numpy_stat(rms.mean),
        "var": _to_numpy_stat(rms.var),
    }


def _assign_stat_value(target, src):
    """Restore a scalar, numpy array, tensor, or dict stat into ``target``."""
    if isinstance(target, dict):
        for k in target.keys():
            if k in src:
                target[k] = _assign_stat_value(target[k], src[k])
        return target
    if isinstance(target, torch.Tensor):
        return torch.as_tensor(src, dtype=target.dtype, device=target.device).clone()
    if isinstance(target, np.ndarray):
        return np.array(src, dtype=target.dtype, copy=True)
    return float(src)


def _restore_rms(rms, state: Optional[dict]) -> None:
    """Restore ``RunningMeanStd`` or ``TensorRunningMeanStd`` statistics from ``state``."""
    if rms is None or not state:
        return
    if "count" in state:
        rms.count = _assign_stat_value(rms.count, state["count"])
    if "mean" in state:
        rms.mean = _assign_stat_value(rms.mean, state["mean"])
    if "var" in state:
        rms.var = _assign_stat_value(rms.var, state["var"])


def _atomic_torch_save(obj, file_path: str) -> None:
    """Write a torch object atomically via a temporary file in the same directory."""
    parent_dir = os.path.dirname(file_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    tmp_path = f"{file_path}.tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, file_path)


class Agent(ABC):
    """Base class for single-agent Deep Reinforcement Learning (DRL).

    This class defines the common interface and shared infrastructure for
    single-agent DRL algorithms in XuanCe. An Agent encapsulates the policy,
    learner, and training/testing logic, while environments are managed
    externally by the runner or provided explicitly by the user.

    The agent can be initialized either with training environments (`envs`)
    or, for inference/testing-only scenarios, without environments but with
    explicit observation and action spaces.

    Args:
        config (Namespace): Configuration object containing hyperparameters,
            runtime settings, and environment specifications.
        envs (Optional[DummyVecEnv | SubprocVecEnv]): Vectorized environments
            used for training. If None, the agent will not initialize training
            environments and must be provided with `observation_space` and
            `action_space` to build networks.
        observation_space (Optional[gymnasium.spaces.Space]): Observation space
            specification used to construct policy networks when `envs` is None.
            Typically obtained from `test_envs.observation_space`.
        action_space (Optional[gymnasium.spaces.Space]): Action space
            specification used to construct policy networks when `envs` is None.
            Typically obtained from `test_envs.action_space`.
        callback (Optional[BaseCallback]): Optional callback object for injecting
            custom logic during training or evaluation (e.g., logging, early
            stopping, or custom hooks).

    Notes:
        - When `envs` is provided, the agent assumes a training context and
          derives observation/action spaces from the environments.
        - When `envs` is None, the agent can still be used for evaluation or
          inference as long as the corresponding spaces are explicitly given.
        - Environment creation and lifecycle management are intentionally
          decoupled from the agent and handled by the runner or user code.
    """

    def __init__(
            self,
            config: Namespace,
            envs: Optional[DummyVecEnv | SubprocVecEnv] = None,
            observation_space: Optional[Space] = None,
            action_space: Optional[Space] = None,
            callback: Optional[BaseCallback] = None
    ):
        set_seed(config.seed)
        # Training settings.
        self.config = config
        self.use_rnn = getattr(config, "use_rnn", False)
        self.use_actions_mask = getattr(config, "use_actions_mask", False)
        self.is_tensor_memory = getattr(self.config, "use_tensor_memory", False)
        self.distributed_training = getattr(config, "distributed_training", False)
        if self.distributed_training:
            self.world_size = int(os.environ['WORLD_SIZE'])
            self.rank = int(os.environ['RANK'])
            master_port = getattr(config, "master_port", None)
            init_distributed_mode(master_port=master_port)
        else:
            self.world_size = 1
            self.rank = 0

        self.gamma = config.gamma
        self.start_training = getattr(config, "start_training", 1)
        self.training_frequency = getattr(config, "training_frequency", 1)
        self.n_epochs = getattr(config, "n_epochs", 1)
        self.device = self.config.device = set_device(self.config.device)

        # Environment attributes.
        if self.is_tensor_memory and envs is not None:
            self.train_envs = TensorEnvWrapper(envs, self.device)
        else:
            self.train_envs = envs
        self.render = config.render
        self.fps = config.fps
        if self.train_envs is None:
            if observation_space is None or action_space is None:
                raise ValueError("Please provide the observation_space and action_space when the envs is not provided."
                                 "Or the networks cannot be built."
                                 "You can get them from test_envs.observation_space and test_envs.action_space.")
            self.n_envs = self.config.parallels
            self.observation_space = observation_space
            self.action_space = action_space
            self.episode_length = self.config.episode_length = None
        else:
            self.train_envs.reset()
            self.n_envs = self.train_envs.num_envs
            self.episode_length = self.config.episode_length = self.train_envs.max_episode_steps
            self.observation_space = self.train_envs.observation_space
            self.action_space = self.train_envs.action_space
        self.current_step = 0
        self.current_episode = np.zeros((self.n_envs,), np.int32)

        # Set normalizations for observations and rewards.
        if self.is_tensor_memory:
            self.obs_rms = TensorRunningMeanStd(shape=space2shape(self.observation_space),
                                                device=self.device, distributed=self.distributed_training)
            self.ret_rms = TensorRunningMeanStd(shape=(), device=self.device, distributed=self.distributed_training)
            self.returns = torch.zeros(size=(self.n_envs,), dtype=torch.float32, device=self.device)
        else:
            self.obs_rms = RunningMeanStd(shape=space2shape(self.observation_space))
            self.ret_rms = RunningMeanStd(shape=())
            self.returns = np.zeros((self.n_envs,), np.float32)
        self.use_obsnorm = config.use_obsnorm
        self.use_rewnorm = config.use_rewnorm
        self.obsnorm_range = config.obsnorm_range
        self.rewnorm_range = config.rewnorm_range

        # Set network's normalizer, initializer, activation.
        self.normalize_fn = NormalizeFunctions[self.config.normalize] if hasattr(self.config, "normalize") else None
        self.initializer = InitializeFunctions[getattr(self.config, "initializer", "orthogonal")]
        self.activation = ActivationFunctions[self.config.activation]

        # Prepare directories.
        if self.distributed_training and self.world_size > 1:
            if self.rank == 0:
                time_string = get_time_string()
                time_string_tensor = torch.tensor(list(time_string.encode('utf-8')), dtype=torch.uint8).to(self.rank)
            else:
                time_string_tensor = torch.zeros(16, dtype=torch.uint8).to(self.rank)

            dist.broadcast(time_string_tensor, src=0)
            time_string = bytes(time_string_tensor.cpu().tolist()).decode('utf-8').rstrip('\x00')
        else:
            time_string = get_time_string()
        seed = f"seed_{self.config.seed}_"
        self.model_dir_load = config.model_dir
        self.model_dir_save = os.path.join(os.getcwd(), config.model_dir, seed + time_string)

        # Create logger.
        if config.logger == "tensorboard":
            log_dir = os.path.join(os.getcwd(), config.log_dir, seed + time_string)
            if self.rank == 0:
                create_directory(log_dir)
            else:
                while not os.path.exists(log_dir):
                    pass  # Wait until the master process finishes creating directory.
            self.writer = SummaryWriter(log_dir)
            self.use_wandb = False
        elif config.logger == "wandb":
            config_dict = vars(config)
            log_dir = config.log_dir
            wandb_dir = Path(os.path.join(os.getcwd(), config.log_dir))
            if self.rank == 0:
                create_directory(str(wandb_dir))
            else:
                while not os.path.exists(str(wandb_dir)):
                    pass  # Wait until the master process finishes creating directory.
            wandb.init(
                config=config_dict,
                project=config.project_name,
                entity=config.wandb_user_name,
                notes=socket.gethostname(),
                dir=wandb_dir,
                group=config.env_id,
                job_type=config.agent,
                name=time_string,
                reinit=True,
                settings=wandb.Settings(start_method="fork")
            )
            # os.environ["WANDB_SILENT"] = "True"
            self.use_wandb = True
        else:
            raise AttributeError("No logger is implemented.")
        self.log_dir = log_dir

        # Prepare necessary components.
        self.model: Optional[Module] = None
        self.learner: Optional[Module] = None
        self.memory: Optional[object] = None
        self._buffer_restored: bool = True
        self.callback = callback or BaseCallback()

        self.meta_data = dict(algo=self.config.agent, env=self.config.env_name, env_id=self.config.env_id,
                              dl_toolbox=self.config.dl_toolbox, device=self.device, seed=self.config.seed,
                              xuance_version=xuance.__version__)

    def save_model(self, model_name, model_path=None):
        if self.distributed_training:
            if self.rank > 0:
                return

        # save the neural networks
        model_path = self.model_dir_save if model_path is None else model_path
        if not os.path.exists(model_path):
            os.makedirs(model_path)
        self.learner.save_model(os.path.join(model_path, model_name))
        # save the observation status
        if self.use_obsnorm:
            obs_norm_path = os.path.join(model_path, "obs_rms.npy")
            observation_stat = _serialize_rms(self.obs_rms)
            np.save(obs_norm_path, observation_stat)

    def load_model(self, path, model=None):
        # load neural networks
        path_loaded = self.learner.load_model(path, model)
        # recover observation status
        if self.use_obsnorm:
            obs_norm_path = os.path.join(path_loaded, "obs_rms.npy")
            if os.path.exists(obs_norm_path):
                observation_stat = np.load(obs_norm_path, allow_pickle=True).item()
                _restore_rms(self.obs_rms, observation_stat)
            else:
                raise RuntimeError(f"Failed to load observation status file 'obs_rms.npy' from {obs_norm_path}!")

    def _get_agent_state(self) -> dict:
        """Return subclass-specific agent runtime state for checkpointing."""
        return {}

    def _load_agent_state(self, state: dict) -> None:
        """Restore subclass-specific agent runtime state from checkpoint."""
        return

    def _can_update_policy(self) -> bool:
        """Return whether step schedule and replay buffer readiness allow policy updates."""
        if not (self.current_step > self.start_training and self.current_step % self.training_frequency == 0):
            return False
        if self.memory is None:
            return True
        min_size = None
        if not getattr(self, "_buffer_restored", True):
            min_size = getattr(self.config, "resume_warmup_steps", None)
        if hasattr(self.memory, "can_sample"):
            return bool(self.memory.can_sample(min_size=min_size))
        return getattr(self.memory, "size", 0) > 0

    @staticmethod
    def _resolve_checkpoint_save_path(checkpoint_path: Optional[str],
                                      checkpoint_name: str,
                                      default_dir: str) -> str:
        """Resolve destination file path for ``save_checkpoint``."""
        if checkpoint_path is None:
            return os.path.join(default_dir, checkpoint_name)
        path_str = str(checkpoint_path)
        if path_str.endswith((".pt", ".pth")):
            return path_str
        return os.path.join(path_str, checkpoint_name)

    @staticmethod
    def _resolve_checkpoint_load_path(checkpoint_path: str,
                                      checkpoint_name: Optional[str] = None) -> str:
        """Resolve an existing checkpoint file from a file path, directory, or seed root."""
        target = os.path.join(checkpoint_path, checkpoint_name) if checkpoint_name is not None else str(checkpoint_path)
        if os.path.isfile(target):
            return target
        if checkpoint_name is None and os.path.isdir(target):
            for candidate_name in ("latest_checkpoint.pt", "checkpoint.pt"):
                candidate = os.path.join(target, candidate_name)
                if os.path.isfile(candidate):
                    return candidate
            seed_dirs = sorted(
                d for d in os.listdir(target)
                if "seed_" in d and os.path.isdir(os.path.join(target, d))
            )
            if seed_dirs:
                latest_seed_dir = os.path.join(target, seed_dirs[-1])
                for candidate_name in ("latest_checkpoint.pt", "checkpoint.pt"):
                    candidate = os.path.join(latest_seed_dir, candidate_name)
                    if os.path.isfile(candidate):
                        return candidate
        raise FileNotFoundError(f"Could not locate checkpoint file from '{target}'.")

    def save_checkpoint(self,
                        checkpoint_path: Optional[str] = None,
                        checkpoint_name: str = "checkpoint.pt",
                        save_buffer: bool = False,
                        extra_state: Optional[dict] = None) -> str:
        """Save complete single-agent training state for exact resume.

        Args:
            checkpoint_path: Destination ``.pt``/``.pth`` file path or directory.
                Defaults to ``self.model_dir_save``.
            checkpoint_name: Filename used when ``checkpoint_path`` is a directory or None.
            save_buffer: Whether to persist the replay buffer into a sibling file
                (only applies when ``self.memory`` implements ``state_dict``).
            extra_state: Optional caller/runner metadata stored inside the checkpoint.

        Returns:
            str: Absolute/resolved path to the saved checkpoint file (empty on non-zero rank).
        """
        if self.distributed_training and self.rank > 0:
            return ""

        resolved_path = self._resolve_checkpoint_save_path(checkpoint_path, checkpoint_name, self.model_dir_save)
        ckpt_dir = os.path.dirname(resolved_path)
        stem = Path(resolved_path).stem

        has_replay_buffer = False
        replay_buffer_file = None
        if save_buffer and self.memory is not None and hasattr(self.memory, "state_dict"):
            replay_buffer_file = f"{stem}_replay_buffer.pt"
            buffer_path = os.path.join(ckpt_dir, replay_buffer_file) if ckpt_dir else replay_buffer_file
            _atomic_torch_save(self.memory.state_dict(), buffer_path)
            has_replay_buffer = True

        checkpoint = {
            "checkpoint_version": 1,
            "algo": getattr(self.config, "agent", None),
            "current_step": int(self.current_step),
            "current_episode": np.array(self.current_episode, dtype=np.int32, copy=True),
            "returns": _to_numpy_stat(self.returns),
            "obs_rms": _serialize_rms(self.obs_rms),
            "ret_rms": _serialize_rms(self.ret_rms),
            "learner": self.learner.state_dict() if self.learner is not None else {},
            "agent_state": self._get_agent_state(),
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            },
            "has_replay_buffer": has_replay_buffer,
            "replay_buffer_file": replay_buffer_file,
            "extra_state": extra_state or {},
        }
        _atomic_torch_save(checkpoint, resolved_path)
        return resolved_path

    def load_checkpoint(self,
                        checkpoint_path: str,
                        checkpoint_name: Optional[str] = None,
                        load_optimizer: bool = True,
                        load_scheduler: bool = True,
                        load_rng: bool = True,
                        load_buffer: Optional[bool] = None) -> dict:
        """Restore complete single-agent training state from a checkpoint file.

        Args:
            checkpoint_path: Path to a checkpoint file, checkpoint directory, or seed root.
            checkpoint_name: Optional filename within ``checkpoint_path``.
            load_optimizer: Whether to restore optimizer states.
            load_scheduler: Whether to restore LR scheduler states.
            load_rng: Whether to restore Python/NumPy/PyTorch RNG states.
            load_buffer: ``None`` restores the sibling replay buffer if recorded;
                ``True`` requires/attempts restoration; ``False`` skips buffer loading.

        Returns:
            dict: The ``extra_state`` dictionary stored in the checkpoint.
        """
        resolved_path = self._resolve_checkpoint_load_path(checkpoint_path, checkpoint_name)
        checkpoint = torch.load(
            resolved_path,
            map_location=_torch_map_location(self.device),
            weights_only=False,
        )

        if self.learner is not None and "learner" in checkpoint:
            self.learner.load_state_dict(
                checkpoint["learner"],
                load_optimizer=load_optimizer,
                load_scheduler=load_scheduler,
            )

        self.current_step = int(checkpoint.get("current_step", 0))

        if "current_episode" in checkpoint and checkpoint["current_episode"] is not None:
            saved_ep = np.asarray(checkpoint["current_episode"], dtype=np.int32)
            if saved_ep.shape == self.current_episode.shape:
                self.current_episode = saved_ep.copy()
            else:
                self.current_episode.fill(0)
                n_copy = min(self.current_episode.size, saved_ep.size)
                self.current_episode.flat[:n_copy] = saved_ep.flat[:n_copy]

        if "returns" in checkpoint and checkpoint["returns"] is not None:
            saved_ret = np.asarray(checkpoint["returns"], dtype=np.float32)
            if self.is_tensor_memory:
                restored_ret = torch.zeros(size=(self.n_envs,), dtype=torch.float32, device=self.device)
                n_copy = min(self.n_envs, saved_ret.size)
                restored_ret[:n_copy] = torch.as_tensor(
                    saved_ret.reshape(-1)[:n_copy], dtype=torch.float32, device=self.device
                )
                self.returns = restored_ret
            else:
                if saved_ret.shape == self.returns.shape:
                    self.returns = saved_ret.copy()
                else:
                    self.returns.fill(0.0)
                    n_copy = min(self.returns.size, saved_ret.size)
                    self.returns.flat[:n_copy] = saved_ret.flat[:n_copy]

        _restore_rms(self.obs_rms, checkpoint.get("obs_rms"))
        _restore_rms(self.ret_rms, checkpoint.get("ret_rms"))
        self._load_agent_state(checkpoint.get("agent_state") or {})

        if load_rng and "rng_state" in checkpoint and checkpoint["rng_state"] is not None:
            rng_state = checkpoint["rng_state"]
            if rng_state.get("python") is not None:
                random.setstate(rng_state["python"])
            if rng_state.get("numpy") is not None:
                np.random.set_state(rng_state["numpy"])
            _restore_torch_rng_states(
                rng_state=rng_state.get("torch"),
                cuda_rng_state=rng_state.get("cuda"),
            )

        should_load_buffer = (
            bool(checkpoint.get("has_replay_buffer", False))
            if load_buffer is None
            else bool(load_buffer)
        )
        replay_buffer_file = checkpoint.get("replay_buffer_file")
        if (
            should_load_buffer
            and replay_buffer_file
            and self.memory is not None
            and hasattr(self.memory, "load_state_dict")
        ):
            ckpt_dir = os.path.dirname(resolved_path)
            buffer_path = os.path.join(ckpt_dir, replay_buffer_file) if ckpt_dir else replay_buffer_file
            if not os.path.isfile(buffer_path):
                raise FileNotFoundError(
                    f"Checkpoint expects replay buffer file '{buffer_path}', but it was not found."
                )
            buffer_state = torch.load(buffer_path, map_location="cpu", weights_only=False)
            self.memory.load_state_dict(buffer_state)
            self._buffer_restored = True
        else:
            self._buffer_restored = False
            if (
                self.memory is not None
                and hasattr(self.memory, "state_dict")
                and hasattr(self.memory, "can_sample")
                and self.current_step > 0
                and not self.memory.can_sample()
                and self.rank == 0
            ):
                print(
                    f"Resumed at step {self.current_step} without replay buffer; "
                    f"policy updates will wait until minimum warmup samples are collected."
                )

        print(f"Successfully loaded checkpoint from '{resolved_path}'.")
        return checkpoint.get("extra_state") or {}

    def log_infos(self, info: dict, x_index: int):
        """
        info: (dict) information to be visualized
        n_steps: current step
        """
        if self.use_wandb:
            for k, v in info.items():
                if v is None:
                    continue
                wandb.log({k: v}, step=x_index)
        else:
            for k, v in info.items():
                if v is None:
                    continue
                if isinstance(v, dict):
                    self.writer.add_scalars(k, v, x_index)
                else:
                    self.writer.add_scalar(k, v, x_index)

    def log_videos(self, info: dict, fps: int, x_index: int = 0):
        if self.use_wandb:
            for k, v in info.items():
                if v is None:
                    continue
                wandb.log({k: wandb.Video(v, fps=fps, format='gif')}, step=x_index)
        else:
            for k, v in info.items():
                if v is None:
                    continue
                self.writer.add_video(k, v, fps=fps, global_step=x_index)

    def _process_observation(self, observations):
        if self.use_obsnorm:
            if isinstance(self.observation_space, Dict):
                for key in self.observation_space.spaces.keys():
                    if self.is_tensor_memory:
                        observations[key] = torch.clip(
                            (observations[key] - self.obs_rms.mean[key]) / (self.obs_rms.std[key] + EPS),
                            -self.obsnorm_range, self.obsnorm_range)
                    else:
                        observations[key] = np.clip(
                            (observations[key] - self.obs_rms.mean[key]) / (self.obs_rms.std[key] + EPS),
                            -self.obsnorm_range, self.obsnorm_range)
            else:
                if self.is_tensor_memory:
                    observations = torch.clip((observations - self.obs_rms.mean) / (self.obs_rms.std + EPS),
                                              -self.obsnorm_range, self.obsnorm_range)
                else:
                    observations = np.clip((observations - self.obs_rms.mean) / (self.obs_rms.std + EPS),
                                           -self.obsnorm_range, self.obsnorm_range)
            return observations
        else:
            return observations

    def _process_reward(self, rewards):
        if self.use_rewnorm:
            if self.is_tensor_memory:
                std = torch.clip(self.ret_rms.std, 0.1, 100)
                return torch.clip(rewards / std, -self.rewnorm_range, self.rewnorm_range)
            else:
                std = np.clip(self.ret_rms.std, 0.1, 100)
                return np.clip(rewards / std, -self.rewnorm_range, self.rewnorm_range)
        else:
            return rewards

    def _to_tensor(self, x):
        if x is None:
            return None
        else:
            return torch.as_tensor(x, device=self.device)

    def _build_representation(self, representation_key: str,
                              input_space: Space[Any],
                              config: Namespace) -> Module:
        """
        Build representation for policies.

        Parameters:
            representation_key (str): The selection of representation, e.g., "Basic_MLP", "Basic_RNN", etc.
            input_space (Optional[Space]): The space of input tensors.
            config: The configurations for creating the representation module.

        Returns:
            representation (Module): The representation Module.
        """
        if representation_key not in REGISTRY_Representation:
            raise AttributeError(f"{representation_key} is not registered in REGISTRY_Representation.")
        input_representations = dict(
            input_shape=space2shape(input_space),
            hidden_sizes=getattr(config, "representation_hidden_size", None),
            normalize=self.normalize_fn,
            initialize=self.initializer,
            activation=self.activation,
            kernels=getattr(config, "kernels", None),
            strides=getattr(config, "strides", None),
            filters=getattr(config, "filters", None),
            fc_hidden_sizes=getattr(config, "fc_hidden_sizes", None),
            image_patch_size=getattr(config, "image_patch_size", None),
            frame_patch_size=getattr(config, "frame_patch_size", None),
            final_dim=getattr(config, "final_dim", None),
            embedding_dim=getattr(config, "embedding_dim", None),
            depth=getattr(config, "depth", None),
            heads=getattr(config, "heads", None),
            FFN_dim=getattr(config, "FFN_dim", None),
            pool=getattr(config, "pool", None),
            channels=getattr(config, "channels", None),
            dim_head=getattr(config, "dim_head", None),
            dropout=getattr(config, "dropout", None),
            emb_dropout=getattr(config, "emb_dropout", None),
            obs_type=getattr(config, "obs_type", None),
            device=self.device
        )
        representation = REGISTRY_Representation[representation_key](**input_representations)
        return representation

    @abstractmethod
    def _build_model(self, *args, **kwargs) -> Module:
        raise NotImplementedError

    def _build_learner(self, *args, **kwargs):
        return REGISTRY_Learners[self.config.learner](*args, **kwargs)

    @abstractmethod
    def get_actions(self, *args, **kwargs):
        raise NotImplementedError

    @abstractmethod
    def train(self, train_steps: int, **kwargs) -> dict:
        raise NotImplementedError

    @abstractmethod
    def test(self,
             test_episodes: int,
             test_envs: Optional[DummyVecEnv | SubprocVecEnv] = None,
             close_envs: bool = True,
             **kwargs):
        raise NotImplementedError

    def finish(self):
        if self.use_wandb:
            wandb.finish()
        else:
            self.writer.close()
        if self.distributed_training:
            if dist.get_rank() == 0:
                if os.path.exists(self.learner.snapshot_path):
                    if os.path.exists(os.path.join(self.learner.snapshot_path, "snapshot.pt")):
                        os.remove(os.path.join(self.learner.snapshot_path, "snapshot.pt"))
                    os.removedirs(self.learner.snapshot_path)
            destroy_process_group()
