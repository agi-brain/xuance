import os
from pathlib import Path
from abc import ABC, abstractmethod
from argparse import Namespace
from xuance.common import Optional, Union

import torch
from xuance.torch import Module

MAX_GPUs = torch.cuda.device_count()


def _normalize_pth_path(path: Union[str, Path]) -> str:
    """Ensure a model file path ends with ``.pth`` without duplicating the suffix."""
    path_str = str(path)
    return path_str if path_str.endswith(".pth") else f"{path_str}.pth"


def _torch_map_location(device: Union[str, torch.device]):
    """Map saved CUDA/CPU tensors safely onto the target ``device``."""
    if device is None:
        return "cpu"
    device_str = str(device)
    if device_str.lower() == "cpu" or not torch.cuda.is_available():
        return "cpu"
    return torch.device(device)


def _state_dict_recursive(obj):
    """Serialize a single object, list, or (nested) dict of objects with ``state_dict()``."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {k: _state_dict_recursive(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_state_dict_recursive(v) for v in obj]
    if hasattr(obj, "state_dict"):
        return obj.state_dict()
    return obj


def _load_state_dict_recursive(obj, state) -> None:
    """Restore a single object, list, or (nested) dict of objects via ``load_state_dict()``."""
    if obj is None or state is None:
        return
    if isinstance(obj, dict):
        if not isinstance(state, dict):
            return
        for k, v in obj.items():
            if k in state and state[k] is not None:
                _load_state_dict_recursive(v, state[k])
        return
    if isinstance(obj, (list, tuple)):
        if not isinstance(state, (list, tuple)):
            return
        for item, item_state in zip(obj, state):
            if item_state is not None:
                _load_state_dict_recursive(item, item_state)
        return
    if hasattr(obj, "load_state_dict"):
        obj.load_state_dict(state)


def _extract_current_lr(optimizer):
    """Extract a scalar learning rate from a single, list, or (nested) dict optimizer."""
    if optimizer is None:
        return None
    if isinstance(optimizer, dict):
        for v in optimizer.values():
            lr = _extract_current_lr(v)
            if lr is not None:
                return lr
        return None
    if isinstance(optimizer, (list, tuple)):
        for v in optimizer:
            lr = _extract_current_lr(v)
            if lr is not None:
                return lr
        return None
    if hasattr(optimizer, "param_groups") and optimizer.param_groups:
        return float(optimizer.param_groups[0]["lr"])
    return None


def _iter_schedulers(scheduler):
    """Yield scheduler leaf instances from a single, list, or (nested) dict scheduler."""
    if scheduler is None:
        return
    if isinstance(scheduler, dict):
        for v in scheduler.values():
            yield from _iter_schedulers(v)
    elif isinstance(scheduler, (list, tuple)):
        for v in scheduler:
            yield from _iter_schedulers(v)
    else:
        yield scheduler


def _restore_torch_rng_states(rng_state=None, cuda_rng_state=None) -> None:
    """Restore PyTorch CPU and CUDA RNG states safely across devices."""
    if rng_state is not None:
        torch.set_rng_state(rng_state.cpu().to(dtype=torch.uint8))

    if cuda_rng_state is not None and torch.cuda.is_available():
        if isinstance(cuda_rng_state, list):
            num_available_gpus = torch.cuda.device_count()
            for i, state in enumerate(cuda_rng_state[:num_available_gpus]):
                if state is not None:
                    torch.cuda.set_rng_state(state.cpu().to(dtype=torch.uint8), device=i)


class Learner(ABC):
    def __init__(self,
                 config: Namespace,
                 model: Module,
                 callback):
        self.value_normalizer = None
        self.config = config
        self.distributed_training = config.distributed_training

        self.episode_length = config.episode_length
        self.learning_rate = getattr(config, "learning_rate", 0.001)
        self.use_linear_lr_decay = getattr(config, "use_linear_lr_decay", False)
        self.end_factor_lr_decay = getattr(config, "end_factor_lr_decay", 1.0)
        self.gamma = getattr(config, "gamma", 0.99)
        self.use_cnn = getattr(config, "use_cnn", False)
        self.use_rnn = getattr(config, "use_rnn", False)
        self.use_actions_mask = getattr(config, "use_actions_mask", False)
        self.model = model
        self.optimizer: Union[dict, list, Optional[torch.optim.Optimizer]] = None
        self.scheduler: Union[dict, list, Optional[torch.optim.lr_scheduler.LinearLR]] = None
        self.callback = callback

        if self.distributed_training:
            self.world_size = int(os.environ['WORLD_SIZE'])
            self.rank = self.device = int(os.environ['RANK'])
            self.snapshot_path = os.path.join(os.getcwd(), config.model_dir, "DDP_Snapshot")
            snapshot_file = os.path.join(self.snapshot_path, "snapshot.pt")
            if os.path.exists(self.snapshot_path):
                if os.path.isfile(snapshot_file):
                    print("Loading Snapshot...")
                    self.load_snapshot(snapshot_file)
            else:
                if self.device == 0:
                    os.makedirs(self.snapshot_path, exist_ok=True)
        else:
            self.world_size = 1
            self.rank = 0
            self.device = config.device

        self.use_grad_clip = config.use_grad_clip
        self.grad_clip_norm = config.grad_clip_norm
        self.device = config.device
        self.model_dir = config.model_dir
        self.total_iters = self.estimate_total_iterations()
        self.iterations = 0

    def estimate_total_iterations(self):
        """Estimated total number of training iterations"""
        start_training = getattr(self.config, "start_training", 0)
        training_frequency = getattr(self.config, "training_frequency", 1)
        total_iters = (self.config.running_steps - start_training) // (training_frequency * self.config.parallels)
        return total_iters

    def get_extra_state(self) -> dict:
        """Return algorithm-specific learner state (primitives or tensors) for checkpointing."""
        return {}

    def load_extra_state(self, state: dict) -> None:
        """Restore algorithm-specific learner state from ``state``."""
        return

    def state_dict(self) -> dict:
        """Return serializable learner state for training checkpoint persistence."""
        return {
            'policy': self.model.state_dict(),
            'optimizer': _state_dict_recursive(self.optimizer),
            'scheduler': _state_dict_recursive(self.scheduler),
            'iterations': int(self.iterations),
            'learning_rate': float(self.learning_rate) if self.learning_rate is not None else None,
            'extra_state': self.get_extra_state(),
        }

    def load_state_dict(self,
                        state: dict,
                        load_optimizer: bool = True,
                        load_scheduler: bool = True) -> None:
        """Restore learner model, optimizer, scheduler, iteration counter, and extra state."""
        if not isinstance(state, dict):
            raise ValueError(f"Expected dict state in load_state_dict, got {type(state).__name__}.")

        if 'policy' in state:
            self.model.load_state_dict(state['policy'], strict=False)
        else:
            self.model.load_state_dict(state, strict=False)
            return

        if load_optimizer and 'optimizer' in state and state['optimizer'] is not None and self.optimizer is not None:
            _load_state_dict_recursive(self.optimizer, state['optimizer'])
            current_lr = _extract_current_lr(self.optimizer)
            if current_lr is not None:
                self.learning_rate = current_lr

        if load_scheduler:
            if 'scheduler' in state and state['scheduler'] is not None and self.scheduler is not None:
                _load_state_dict_recursive(self.scheduler, state['scheduler'])
            elif hasattr(self.config, 'rt_epoch'):
                self._safe_scheduler_step()

        if 'iterations' in state and state['iterations'] is not None:
            self.iterations = int(state['iterations'])

        extra_state = state.get('extra_state')
        if extra_state:
            self.load_extra_state(extra_state)

    def save_model(self, model_path):
        model_path = _normalize_pth_path(model_path)
        parent_dir = os.path.dirname(model_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        checkpoint = self.state_dict()
        checkpoint['rng_state'] = torch.get_rng_state()
        checkpoint['cuda_rng_state'] = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        torch.save(checkpoint, model_path)
        if self.distributed_training:
            self.save_snapshot()

    def load_model(self, path, model=None):
        target_base = os.path.join(path, model) if model is not None else str(path)
        candidates = [target_base, _normalize_pth_path(target_base), f"{target_base}.pth"]
        model_path = None
        for candidate in candidates:
            if os.path.isfile(candidate):
                model_path = candidate
                break

        if model_path is not None:
            dir_name = os.path.dirname(model_path)
        else:
            if not os.path.isdir(path):
                raise RuntimeError(f"The path '{path}' is not a valid directory or file!")
            folder_names = [f for f in os.listdir(path) if "seed_" in f and os.path.isdir(os.path.join(path, f))]
            folder_names.sort()
            if not folder_names:
                raise RuntimeError(f"No model files with 'seed_' found in '{path}'!")
            seed_path = Path(os.path.join(path, folder_names[-1]))
            dir_name = str(seed_path)
            model_names = sorted(seed_path.glob("*.pth"))
            if len(model_names) == 0:
                raise FileNotFoundError(f"No .pth file found in {seed_path}")
            final_candidates = [f for f in model_names if "final_train_model.pth" in f.name]
            model_path = str(final_candidates[0] if final_candidates else model_names[-1])

        checkpoint = torch.load(
            str(model_path),
            map_location=_torch_map_location(self.device),
            weights_only=True,
        )
        self.load_state_dict(checkpoint)
        if isinstance(checkpoint, dict):
            _restore_torch_rng_states(
                rng_state=checkpoint.get('rng_state'),
                cuda_rng_state=checkpoint.get('cuda_rng_state'),
            )

        print(f"Successfully load model from '{model_path}'.")
        return dir_name

    def load_snapshot(self, snapshot_path):
        snapshot_file = (
            os.path.join(snapshot_path, "snapshot.pt")
            if os.path.isdir(snapshot_path)
            else snapshot_path
        )
        snapshot = torch.load(
            snapshot_file,
            map_location=_torch_map_location(self.device),
            weights_only=True,
        )

        if "MODEL_STATE" in snapshot:
            self.model.load_state_dict(snapshot["MODEL_STATE"])
        elif "policy" in snapshot:
            self.load_state_dict(snapshot)
            _restore_torch_rng_states(
                rng_state=snapshot.get("rng_state"),
                cuda_rng_state=snapshot.get("cuda_rng_state"),
            )

        print("Resuming training from snapshot (including optimizer/rng state).")

    def save_snapshot(self):
        snapshot = self.state_dict()
        snapshot["rng_state"] = torch.get_rng_state()
        snapshot["cuda_rng_state"] = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        snapshot_pt = os.path.join(self.snapshot_path, "snapshot.pt")
        os.makedirs(self.snapshot_path, exist_ok=True)
        torch.save(snapshot, snapshot_pt)

    def _safe_scheduler_step(self):
        if not hasattr(self, 'scheduler') or self.scheduler is None:
            return

        if not hasattr(self.config, 'rt_epoch'):
            return
        try:
            train_steps = self.config.running_steps // self.config.parallels
            eval_interval = self.config.eval_interval // self.config.parallels
            num_epoch = max(1, int(train_steps / max(1, eval_interval)))
            current_iters = int(self.total_iters * self.config.rt_epoch / num_epoch)
            for sched in _iter_schedulers(self.scheduler):
                try:
                    sched.step(current_iters)
                except TypeError as e:
                    if "positional argument" in str(e) or "takes 1 positional argument" in str(e):
                        sched.step()
                    else:
                        raise
            print(f"scheduler.step success, rt_epoch={self.config.rt_epoch}")
        except Exception as e:
            print(f"scheduler.step failure: {e}")

    @abstractmethod
    def update(self, *args, **kwargs):
        raise NotImplementedError
