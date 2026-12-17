# XuanCe x Genesis: Unitree G1 Humanoid Locomotion & Agile Backflip

This example integrates the GPU-native **Genesis** physics simulator with XuanCe's **PPO** agent via `NativeVecEnv` and zero-copy `TensorEnvWrapper` / `TensorOnPolicyBuffer`, training a **Unitree G1 (12-DoF)** humanoid directly on CUDA for dynamic running with projectile impact recovery and standing 360-degree backflips.

## Features

- **GPU-Native Single-Agent Vectorization (`NativeVecEnv`)**: Steps hundreds of Unitree G1 humanoids in parallel directly on CUDA without CPU/NumPy roundtrips.
- **Automatic Unitree G1 Asset Caching**: Downloads and caches `g1_12dof.urdf` and its 27 STL meshes under `~/.cache/xuance/assets/unitree_g1`.
- **Two End-to-End Showcases**:
  - **Dynamic Running & Impact Recovery (`UnitreeG1-RunPush-v0`)**: Tracks forward velocity commands while surviving mid-stride crimson sphere impacts.
  - **Standing 360-Degree Backflip (`UnitreeG1-Backflip-v0`)**: Executes a deep crouch, explosive upward launch, compact mid-air tuck (`360°+`), and upright stuck landing over a canonical `2.80s` (`140`-step) horizon.
- **Automated 2x2 Evolution Media Export**: Renders milestone comparisons (`0%`, `15%`, `50%`, `100%`) into synchronized 2x2 MP4 videos, `0.5x` slow-motion hero MP4, GIF previews, 8-frame chronophotography strips, keyframe sheets, and structured JSON metrics via in-process PyAV.
- **Interactive 3D Viewer**: Launch the live Genesis 3D window to inspect either trained policy from free camera angles.

## Supported Scenarios

| Env ID | Obs / Act Dim | Control Rate | Task Description |
| --- | --- | --- | --- |
| `UnitreeG1-RunPush-v0` | `50` / `12` | `50 Hz` (`dt=0.02s`, `4` substeps) | Dynamic bipedal running with periodic push impulses / flying-sphere impacts |
| `UnitreeG1-Backflip-v0` | `50` / `12` | `50 Hz` (`dt=0.02s`, `4` substeps) | Standing 360-degree backward somersault & upright stuck landing |
| `UnitreeG1-Stand-v0` | `50` / `12` | `50 Hz` (`dt=0.02s`, `4` substeps) | In-place standing balance under random disturbances |

## Demo Media & Visual Showcase

### Standing 360-Degree Backflip (`UnitreeG1-Backflip-v0`)

![Unitree G1 Standing 360-Degree Backflip Evolution](assets/g1_backflip_preview.gif)

### Dynamic Running & Impact Recovery (`UnitreeG1-RunPush-v0`)

![Unitree G1 Dynamic Running & Impact Recovery Evolution](assets/g1_run_push_preview.gif)

## Empirical Benchmark Results

Measured locally on an **NVIDIA GeForce RTX 4060 Laptop GPU** (`8 GB` VRAM, `parallels=512`, `dt=0.02s`, PyTorch + Genesis `1.4.5`):

### 1. Dynamic Running & Crimson Sphere Impact Recovery (`UnitreeG1-RunPush-v0`)

Trained for `10.0M` steps; evaluated deterministically over `340` steps (`6.80 s`) at target speed `vx = 1.4 m/s` with `3` mid-stride projectile impacts (`eval_summary.json`):

| Training Stage | Steps | Mean `vx` (m/s) | Impacts Survived | Survived All 340 Steps (`fall_step`) |
| --- | --- | --- | --- | --- |
| `STAGE 1 · UNTRAINED (0%)` | `0.0M` | `0.541` | `0 / 3` | `False` (`71`) |
| `STAGE 2 · EARLY GAIT (15%)` | `1.5M` | `0.961` | `3 / 3` | `False` (`307`) |
| `STAGE 3 · RUNNING (50%)` | `5.0M` | `1.066` | `3 / 3` | `True` (`None`) |
| `STAGE 4 · PUSH RECOVERY (100%)` | `10.0M` | **`1.286`** | **`3 / 3`** | **`True` (`None`)** |

### 2. Standing 360-Degree Backflip & Stuck Landing (`UnitreeG1-Backflip-v0`)

Trained across initial `7.0M` steps (`stage0`–`stage2`) + low-entropy `+3.5M` Stage-4 refinement (`10.5M` cumulative steps, `ent_coef=0.0005`, `lr=0.0004`); evaluated deterministically over `140` steps (`2.80 s`, `eval_summary.json`):

| Training Stage | Steps | Max Flip Angle | Final Angle | Peak Height | Survived All 140 Steps (`fall_step`) | Clean Landing (`landed_clean`) |
| --- | --- | --- | --- | --- | --- | --- |
| `STAGE 1 · UNTRAINED (0%)` | `0.0M` | `9.69°` | `-14.53°` | `0.784 m` | `False` (`41`) | `False` |
| `STAGE 2 · EARLY JUMP (15%)` | `1.1M` | `121.65°` | `93.61°` | `1.012 m` | `False` (`49`) | `False` |
| `STAGE 3 · ROTATING (50%)` | `3.5M` | `432.68°` | `432.68°` | `1.455 m` | `False` (`76`) | `False` |
| `STAGE 4 · 360 BACKFLIP (100%)` | `10.5M` | **`372.53°`** | **`351.26°`** | **`1.572 m`** | **`True` (`None`)** | **`True`** |

> Batch deterministic check (`parallels=64`) on `stage3_final.pt`: **64 / 64 (`100%`)** survived all `140` steps with clean upright landings (`mean_len=140.0`, `flip_mean=372.5°`, `gz=-0.99`).

## Prerequisites

```bash
pip install genesis-world
```

Set low CPU thread contention when training on multi-env CUDA rigs:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

## Quickstart

Keep `--output-dir` outside the `xuance/` git working tree (for example `../demo_outputs/...`).

### 1. Dynamic Running & Impact Recovery (`UnitreeG1-RunPush-v0`)

Train end-to-end and export the 2x2 evolution video, hero MP4, GIF, and keyframes:

```bash
python examples/GenesisHumanoid/g1_run_push_demo.py --mode all --parallels 512 --running-steps 10000000 --output-dir ../demo_outputs/g1_run_push
```

Re-render videos from existing checkpoints or launch the 3D viewer:

```bash
python examples/GenesisHumanoid/g1_run_push_demo.py --mode evolution-video --output-dir ../demo_outputs/g1_run_push
python examples/GenesisHumanoid/g1_run_push_demo.py --mode viewer --output-dir ../demo_outputs/g1_run_push
```

### 2. Standing 360-Degree Backflip (`UnitreeG1-Backflip-v0`)

Train end-to-end (`--ent-coef 0.001` default prevents ankle std inflation on landing) and export all showcase deliverables:

```bash
python examples/GenesisHumanoid/g1_backflip_demo.py --mode all --parallels 512 --running-steps 8000000 --output-dir ../demo_outputs/g1_backflip
```

Optionally refine Stage 4 from a saved checkpoint with tighter entropy and learning rate while preserving Stages 1–3:

```bash
python examples/GenesisHumanoid/g1_backflip_demo.py --mode all --parallels 512 --running-steps 3500000 --ent-coef 0.0005 --lr 0.0004 --resume-ckpt ../demo_outputs/g1_backflip/checkpoints/stage3_final.pt --output-dir ../demo_outputs/g1_backflip
```

Re-render from existing checkpoints or launch the interactive 3D viewer:

```bash
python examples/GenesisHumanoid/g1_backflip_demo.py --mode evolution-video --output-dir ../demo_outputs/g1_backflip
python examples/GenesisHumanoid/g1_backflip_demo.py --mode viewer --output-dir ../demo_outputs/g1_backflip
```

## Output Directory Layout

- `checkpoints/`: `stage0_untrained.pt`, `stage1_early.pt`, `stage2_mid.pt`, `stage3_final.pt`, `stage_best.pt`
- `training_metrics.json` & `eval_summary.json`: per-rollout telemetry and 4-stage deterministic evaluation summaries
- **RunPush exports**: `g1_evolution_2x2.mp4`, `g1_stage4_hero.mp4`, `g1_evolution_preview.gif`, `g1_evolution_keyframes.png`
- **Backflip exports**: `g1_backflip_evolution_2x2.mp4`, `g1_backflip_hero_slowmo.mp4`, `g1_backflip_preview.gif`, `g1_backflip_arc_strip.png`, `g1_backflip_keyframes.png`
