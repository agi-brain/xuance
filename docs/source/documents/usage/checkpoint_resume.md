# Checkpoint & Resume Training (Single-Agent PyTorch DRL)

XuanCe provides end-to-end training-state checkpointing and resume support for **single-agent PyTorch DRL** experiments across the Buffer, Learner, Agent, and `RunnerDRL` layers.

> **Current Scope:** Checkpointing and resume via `save_checkpoint`, `load_checkpoint`, and `RunnerDRL` currently target **single-agent PyTorch (`dl_toolbox: "torch"`)** algorithms. Multi-agent (`RunnerMARL`) and TensorFlow / MindSpore backends are outside the current scope and retain their existing `save_model` / `load_model` interfaces.

---

## 1. `save_model` vs. `save_checkpoint`

XuanCe separates lightweight model-weight persistence (`save_model` / `load_model`) from full training-state checkpointing (`save_checkpoint` / `load_checkpoint`):

| Feature | `save_model` / `load_model` | `save_checkpoint` / `load_checkpoint` |
|---|---|---|
| **Primary Use Case** | Evaluation (`mode="test"`), inference, best-model snapshots | Interrupted training recovery (`resume_from`), periodic fault-tolerant snapshots |
| **File Format** | `<name>.pth` + optional `obs_rms.npy` | `<name>.pt` + optional sibling `<stem>_replay_buffer.pt` |
| **Learner Weights, Optimizer & LR Scheduler** | ✅ Saved (`policy`, `optimizer`, `scheduler`, `iterations`, `extra_state`) | ✅ Saved (`policy`, `optimizer`, `scheduler`, `iterations`, `extra_state`) |
| **Agent Progress & Normalization** | `obs_rms` only | ✅ `current_step`, `current_episode`, `returns`, `obs_rms`, `ret_rms`, exploration schedules (`e_greedy`, `noise_scale`, `PER_beta`, etc.) |
| **Full RNG State** | PyTorch CPU & CUDA RNG | ✅ Python `random`, NumPy `np.random`, PyTorch CPU & CUDA RNG |
| **Off-Policy Replay Buffer** | ❌ Not saved | ✅ Optional via `save_buffer=True` (stored in a separate sibling file) |
| **Runner Progress & Benchmark CSV Continuity** | ❌ Not tracked | ✅ `next_epoch`, `best_scores_info`, `best_model_time_iso`, cumulative `elapsed_seconds`, CSV truncation/append |
| **Atomic Write Protection** | Standard `torch.save` | ✅ Writes to `<file>.tmp` then atomically replaces via `os.replace` |

---

## 2. What State Is Preserved

Across the single-agent PyTorch stack, a full checkpoint preserves the following state:

| Layer | Preserved State | Notes |
|---|---|---|
| **Learner** (`xuance.torch.learners.base.drl_learner.Learner`) | `policy` (`state_dict`), `optimizer` (single, `list`, or nested `dict`), `scheduler` (single, `list`, or nested `dict`), `iterations`, `learning_rate`, `extra_state` | `extra_state` captures algorithm-specific learner state such as `log_alpha` + `alpha_optimizer` (SAC/SAC-Discrete/TQC), `critic_iterations` (TRPO), `policy_iterations` + `value_iterations` (PPG), and `kl_coef` (PPO-KL). |
| **Agent** (`xuance.torch.agents.base.agent.Agent` & subclasses) | `current_step`, `current_episode`, `returns`, `obs_rms`, `ret_rms`, `agent_state` | Supports both NumPy (`RunningMeanStd`) and GPU tensor (`TensorRunningMeanStd`) normalizers, including `Dict` observation spaces. `agent_state` preserves `e_greedy` / `egreedy`, `noise_scale`, `epsilon` (PDQN family), and `PER_beta` (PER-DQN / RainbowDQN). |
| **Replay Buffer** (`memory_tools.py` & `tensor_memory.py`) | Valid slices `[0:size]`, `ptr`, `size`, `n_envs`, `buffer_size`, plus PER segment-tree leaf priorities, `_max_priority`, and Rainbow n-step pending queues | Only written when `save_buffer=True`. Stored in `<ckpt_dir>/<stem>_replay_buffer.pt` so model/state checkpoints stay decoupled from large buffers. |
| **RNG** | `random.getstate()`, `np.random.get_state()`, `torch.get_rng_state()`, `torch.cuda.get_rng_state_all()` | Cross-device safe: CUDA RNG tensors are converted to CPU `uint8` on restore and clipped to available GPU count. |
| **Runner** (`RunnerDRL`) | `mode`, `running_steps` (train mode) or `next_epoch`, `best_scores_info`, `best_model_time_iso`, `elapsed_seconds` (benchmark mode) | Prevents overwriting `test_scores.csv` / `learning_curve.csv`, skips redundant step-0 evaluation on resume, and keeps `best_model` intact. |

---

## 3. Quick Start with `RunnerDRL`

You can configure checkpointing and resuming either through arguments passed to `runner.run(...)` or in your `config` / YAML / `parser_args` namespace (`runner.run(...)` keyword arguments take precedence over `config`).

### 3.1 Periodic Checkpointing & Resume in `train` Mode

```python
from argparse import Namespace
from xuance import get_runner

# Phase 1: Train with periodic checkpoints every 5,000 env steps
args = Namespace(
    dl_toolbox="torch",
    device="cpu",
    running_steps=20000,
    checkpoint_interval=5000,
    checkpoint_dir="./checkpoints/ppo_cartpole",
)
runner = get_runner(algo="ppo", env="classic_control", env_id="CartPole-v1", parser_args=args)
runner.run(mode="train")
```

If training stops after step 10,000, resume to reach the target `running_steps=20000`:

```python
# Phase 2: Resume from the saved checkpoint (only runs the remaining 10,000 steps)
resume_args = Namespace(
    dl_toolbox="torch",
    device="cpu",
    running_steps=20000,
    checkpoint_interval=5000,
    checkpoint_dir="./checkpoints/ppo_cartpole",
    resume_from="./checkpoints/ppo_cartpole/latest_checkpoint.pt",
)
runner = get_runner(algo="ppo", env="classic_control", env_id="CartPole-v1", parser_args=resume_args)
runner.run(mode="train")
```

### 3.2 Benchmark Mode with Automatic Checkpoints & CSV Continuity

In `benchmark` mode, passing `save_checkpoint=True` (or `checkpoint_interval`) writes `latest_checkpoint.pt` under `<result_dir>/checkpoints/` (or a custom `checkpoint_dir`). When resuming with `resume_from` and the same `result_dir`:

- `RunnerDRL` restores `start_epoch` (`next_epoch`), `best_scores_info`, `best_model_time_iso`, and cumulative `elapsed_seconds`.
- Existing `test_scores.csv` and `learning_curve.csv` are preserved up to `step <= current_step` (eliminating duplicate rows if a crash occurred mid-epoch) and appended cleanly from there.
- `best_model` is only overwritten when a subsequent evaluation strictly exceeds the restored `best_scores_info["mean"]`.

```python
from argparse import Namespace
from xuance import get_runner

# Phase 1: Initial benchmark run
runner = get_runner(
    algo="dqn",
    env="classic_control",
    env_id="CartPole-v1",
    parser_args=Namespace(
        dl_toolbox="torch",
        device="cpu",
        running_steps=20000,
        eval_interval=2000,
    ),
)
runner.run(
    mode="benchmark",
    benchmark_result_path="./results/dqn_cartpole",
    save_checkpoint=True,
    save_buffer=True,  # Persist replay buffer for vector environments
)

# Phase 2: Resume in the same benchmark_result_path (extending to 40,000 steps or recovering from interruption)
runner_resumed = get_runner(
    algo="dqn",
    env="classic_control",
    env_id="CartPole-v1",
    parser_args=Namespace(
        dl_toolbox="torch",
        device="cpu",
        running_steps=40000,
        eval_interval=2000,
    ),
)
runner_resumed.run(
    mode="benchmark",
    benchmark_result_path="./results/dqn_cartpole",
    resume_from="./results/dqn_cartpole/checkpoints/latest_checkpoint.pt",
    save_buffer=True,
)
```

### 3.3 `RunnerDRL` Options Reference

All parameters below can be passed either as keyword arguments to `runner.run(...)` or as attributes on `config` (e.g., via YAML or `parser_args`):

| Parameter | Type | Default | Description |
|---|---|---|---|
| `resume_from` | `str \| None` | `None` | Path to a checkpoint file (`.pt`), checkpoint directory (auto-resolves `latest_checkpoint.pt` / `checkpoint.pt`), or `seed_*` root directory. |
| `save_checkpoint` | `bool` | `False` | When `True` in `train`, saves `latest_checkpoint.pt` at the end of training; when `True` in `benchmark`, saves `latest_checkpoint.pt` after every epoch (unless `checkpoint_interval` specifies a coarser frequency). Automatically enabled during resumed `benchmark` runs. |
| `checkpoint_interval` | `int \| None` | `None` | Environment-step interval between periodic `latest_checkpoint.pt` writes. In `train` mode, training runs in chunks of `checkpoint_interval // n_envs` steps. In `benchmark` mode, saves whenever elapsed steps since the last checkpoint reach `checkpoint_interval` (and on the final epoch). |
| `checkpoint_dir` | `str \| None` | `None` | Directory (or explicit `.pt` path) for saving checkpoints. Defaults to `agent.model_dir_save` in `train` mode and `<benchmark_result_path>/checkpoints` in `benchmark` mode. |
| `benchmark_result_path` | `str \| None` | `self.config.result_dir` | Output directory in `benchmark` mode (`get_runner` sets `config.result_dir` to `results/<algo>/<env_id>`, so pass `benchmark_result_path` explicitly when customizing). |
| `save_buffer` | `bool` | `False` | Whether to persist the off-policy replay buffer into `<stem>_replay_buffer.pt`. Ignored for on-policy agents. |
| `load_buffer` | `bool \| None` | `None` | `None` automatically loads the sibling replay buffer if `has_replay_buffer` is `True` in the checkpoint; `False` skips loading the buffer even if present on disk; `True` requests restoration if recorded. |
| `resume_warmup_steps` | `int \| None` | `None` | Optional config setting (`config.resume_warmup_steps`): minimum number of transitions required in the replay buffer before policy updates resume when the replay buffer was **not** restored. Defaults to `buffer.batch_size` (or `2` minimum for `PerOffPolicyBuffer`). |

---

## 4. Off-Policy Replay Buffer Strategy

### 4.1 Why `save_buffer=False` Is the Default

Replay buffers vary dramatically in disk and I/O cost depending on the observation space:

| Environment Type | Example (`buffer_size=100,000`, `obs` + `next_obs`) | Recommended Setting |
|---|---|---|
| **Low-dim Vector States** | CartPole (`(4,)` float32): ~4 MB; MuJoCo HalfCheetah (`(17,)` float32): ~14 MB | `save_buffer=True` (fast, near-exact off-policy continuation) |
| **Pixel / Atari States** | Atari (`(84, 84, 4)` uint8): ~5.6 GB at 100k steps, ~28 GB at 500k steps | `save_buffer=False` (avoids multi-GB writes and disk exhaustion) |

To keep checkpoints fast and disk-safe by default, `save_buffer` defaults to `False`. Whenever `save_buffer=True` is enabled, XuanCe:
1. Slices **only the populated region** (`[:, :size]` or `[:size]`), never dumping uninitialized tail capacity.
2. Stores the buffer in a **separate overwritten sibling file** (`<stem>_replay_buffer.pt`) rather than embedding it inside `<stem>.pt`.

### 4.2 Supported Single-Agent Buffers

All single-agent off-policy buffers in `xuance/common/memory_tools.py` and `xuance/torch/utils/tensor_memory.py` implement `state_dict()`, `load_state_dict()`, `sample_count`, and `can_sample()`:

- `DummyOffPolicyBuffer` and `DummyOffPolicyBuffer_Atari` (DQN, DDQN, DuelDQN, C51, QRDQN, DDPG, TD3, SAC, TQC, NoisyDQN, PDQN/MPDQN/SPDQN, CURL, DrQ, SPR) — including `Dict` observation spaces.
- `TensorOffPolicyBuffer` and `TensorOffPolicyBufferAtari` (`use_tensor_memory=True` GPU/CPU tensor buffers).
- `PerOffPolicyBuffer` (PER-DQN) — preserves transition arrays plus per-environment `SumSegmentTree` / `MinSegmentTree` leaf priorities and `_max_priority`.
- `PerNStepOffPolicyBuffer` and `PerNStepOffPolicyBuffer_Atari` (Rainbow DQN) — preserves flat transition arrays, `discounts`, segment-tree leaf priorities, `_max_priority`, and pending `_n_step_buffers` deques.
- `RecurrentOffPolicyBuffer` (DRQN) — preserves stored `EpisodeBuffer` sequences and metadata.

### 4.3 Empty-Buffer Warmup Safety Guard

When an off-policy agent resumes **without** a saved replay buffer (`save_buffer=False` or `load_buffer=False`), `self.current_step` is already greater than `self.start_training`. Without a guard, `OffPolicyAgent` would immediately attempt `memory.sample()` on an empty or 1-transition buffer—crashing `PerOffPolicyBuffer` / `PerNStepOffPolicyBuffer` / `RecurrentOffPolicyBuffer`, or causing severe single-sample overfitting in `DummyOffPolicyBuffer`.

XuanCe protects all single-agent off-policy training loops (`OffPolicyAgent`, `PerDQN_Agent`, `RainbowDQN_Agent`, `DRQN_Agent`, `NoisyDQN_Agent`, and `PDQN_Agent` / `MPDQN_Agent` / `SPDQN_Agent`) via `_can_update_policy()`:

- Updates are gated by both the step schedule (`current_step > start_training` and `current_step % training_frequency == 0`) **and** `memory.can_sample(min_size=...)`.
- When resuming with an empty buffer (`_buffer_restored == False`), `load_checkpoint` logs an informational notice and `_can_update_policy()` defers gradient updates until `memory.sample_count >= max(1, resume_warmup_steps or batch_size)` (and `size >= 2` for `PerOffPolicyBuffer`).

---

## 5. Algorithm-Specific State & Extending Custom Algorithms

### 5.1 Built-In Extra State Coverage

Beyond generic network weights, optimizers, and LR schedulers, XuanCe automatically saves and restores algorithm-specific runtime state for:

| Component | Algorithm(s) | State Restored |
|---|---|---|
| **Entropy Tuning** | `SAC`, `SACDis`, `TQC` | `log_alpha` (copied in-place to preserve `alpha_optimizer` parameter references), `alpha`, and `alpha_optimizer` state dict |
| **Multi-Phase Counters** | `TRPO`, `PPG` | `critic_iterations` (TRPO); `policy_iterations` and `value_iterations` (PPG) |
| **Adaptive KL Penalty** | `PPOKL` | `kl_coef` |
| **Exploration & PER Schedules** | `DQN`/`DDPG`/`TD3`/`SAC`, `PerDQN`, `RainbowDQN`, `DRQN`, `NoisyDQN`, `PDQN`/`MPDQN`/`SPDQN` | `e_greedy` / `egreedy`, `noise_scale` (synced to `model.noise_scale` in NoisyDQN), `epsilon` (PDQN family), `PER_beta` |

### 5.2 Extending Custom Learners & Agents

If you write a custom single-agent algorithm with additional stateful attributes outside `self.model` and `self.optimizer`, override these hooks:

```python
from xuance.torch.learners import Learner
from xuance.torch.agents import OffPolicyAgent


class MyCustomLearner(Learner):
    def __init__(self, config, model, callback):
        super().__init__(config, model, callback)
        self.custom_coef = 1.0

    def get_extra_state(self) -> dict:
        # Learner.load_model calls torch.load with weights_only=True.
        # Use Python primitives or PyTorch tensors here.
        return {"custom_coef": float(self.custom_coef)}

    def load_extra_state(self, state: dict) -> None:
        if "custom_coef" in state:
            self.custom_coef = float(state["custom_coef"])


class MyCustomAgent(OffPolicyAgent):
    # Initialize self.my_schedule in your agent before saving a checkpoint.
    def _get_agent_state(self) -> dict:
        state = super()._get_agent_state()
        state["my_schedule"] = float(self.my_schedule)
        return state

    def _load_agent_state(self, state: dict) -> None:
        super()._load_agent_state(state)
        if "my_schedule" in state:
            self.my_schedule = float(state["my_schedule"])
```

---

## 6. Low-Level Agent & Learner API

When orchestrating training loops manually without `RunnerDRL`, call `Agent.save_checkpoint` and `Agent.load_checkpoint` directly:

```python
# Save a checkpoint during custom training
ckpt_path = agent.save_checkpoint(
    checkpoint_path="./my_ckpts",
    checkpoint_name="step_10000.pt",
    save_buffer=True,
    extra_state={"custom_epoch": 5},
)

# Later, construct a fresh agent with the same config and restore full state
extra = agent.load_checkpoint(
    checkpoint_path="./my_ckpts/step_10000.pt",
    load_optimizer=True,
    load_scheduler=True,
    load_rng=True,
    load_buffer=None,  # None = restore sibling buffer if recorded
)
assert extra["custom_epoch"] == 5
```

`load_checkpoint` returns the metadata passed to `save_checkpoint(extra_state=...)`. With the custom classes from Section 5.2, read the restored coefficient from `agent.learner.custom_coef` and the schedule from `agent.my_schedule`.

### Method Signatures

- **`Agent.save_checkpoint(checkpoint_path=None, checkpoint_name="checkpoint.pt", save_buffer=False, extra_state=None) -> str`**
  - If `checkpoint_path` ends with `.pt` or `.pth`, it is used as the full file path; otherwise it is treated as a directory (defaulting to `self.model_dir_save`) joined with `checkpoint_name`.
  - Returns the saved file path (or `""` on non-zero DDP ranks).
- **`Agent.load_checkpoint(checkpoint_path, checkpoint_name=None, load_optimizer=True, load_scheduler=True, load_rng=True, load_buffer=None) -> dict`**
  - Accepts a `.pt`/`.pth` file path, a directory containing `latest_checkpoint.pt` / `checkpoint.pt`, or a `model_dir` containing `seed_*` folders (selecting the latest folder).
  - Returns the `extra_state` dict stored at save time (`{}` if none).
- **`Learner.state_dict() -> dict` / `Learner.load_state_dict(state, load_optimizer=True, load_scheduler=True) -> None`**
  - Handles single, `list`, and (nested) `dict` optimizers and LR schedulers uniformly, and preserves backward compatibility with legacy raw `state_dict` files as well as `config.rt_epoch` scheduler stepping.

---

## 7. Backward Compatibility & Troubleshooting

- **Legacy `.pth` Checkpoints & `rt_epoch`**: Existing `.pth` files saved by earlier XuanCe versions (even raw model `state_dict` files without `'policy'`, `'scheduler'`, `'iterations'`, or `'extra_state'` keys) still load cleanly via `agent.load_model(...)`. If `'scheduler'` is absent and `config.rt_epoch` is set, `Learner.load_state_dict` falls back to `_safe_scheduler_step()`.
- **No `.pth.pth` Double Suffix**: `Learner.save_model` normalizes paths so passing `"final_train_model"` or `"final_train_model.pth"` always writes `final_train_model.pth`, while `load_model` still finds legacy `.pth.pth` files if any exist on disk.
- **Cross-Device Loading (GPU ↔ CPU)**: Both `load_model` and `load_checkpoint` map tensors onto `self.device` safely even when `torch.cuda.device_count() == 0`, and slice saved CUDA RNG states to the number of locally available GPUs.
- **Changing `parallels` (`n_envs`) on Resume**:
  - `current_episode` and `returns` automatically truncate or zero-pad to match the new `self.n_envs`.
  - Off-policy replay buffers validate `saved_n_envs == self.n_envs` (except `RecurrentOffPolicyBuffer`, which validates `len(episodes) <= self.n_size`). If you change `parallels` when resuming an off-policy run, pass `load_buffer=False` and let the buffer refill safely via the warmup guard.
- **Resuming Benchmark Runs into a New `result_dir`**: If you resume from a checkpoint into a fresh `result_dir`, new `test_scores.csv` and `learning_curve.csv` files will be created starting from the resumed `current_step`, while `best_scores_info` is still preserved from the checkpoint.
