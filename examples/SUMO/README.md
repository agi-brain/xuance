# XuanCe × SUMO: Single-Agent Traffic Signal Control (DRL)

[SUMO (Simulation of Urban MObility)](https://eclipse.dev/sumo/) + [`sumo-rl`](https://github.com/LucasAlegre/sumo-rl) provides microscopic traffic simulation benchmarks for Reinforcement Learning-based Traffic Signal Control (TSC).

XuanCe integrates single-agent SUMO traffic signal control through [`SUMO_Env`](../../xuance/environment/single_agent_env/sumo.py) (`env_name: "SUMO"`), offering automatic `SUMO_HOME` discovery, built-in `sumo-rl` single-intersection presets, custom `.net.xml` / `.rou.xml` support, episode traffic KPI extraction, and a headless OpenCV telemetry dashboard (`render("rgb_array")`).

<p align="center">
  <img src="../../docs/source/_static/figures/sumo/sumo_2way_dqn.gif" width="600" alt="XuanCe x SUMO Traffic Signal Control Dashboard"/>
  <br/>
  <sub><i>Headless live top-down intersection &amp; telemetry dashboard rendered via <code>sumo_demo.py --save-gif</code> (DQN on <code>2way-single-intersection</code>)</i></sub>
</p>

---

## Visual Showcase

Both demos are rendered headlessly (`use_gui: False`) directly from live TraCI vehicle coordinates, lane geometry, and traffic-signal states (`render("rgb_array")`):

| DQN on `2way-single-intersection` | PPO on `cologne1` (RESCO) |
| :---: | :---: |
| <img src="../../docs/source/_static/figures/sumo/sumo_2way_dqn.gif" width="380" alt="DQN on 2way-single-intersection"/> | <img src="../../docs/source/_static/figures/sumo/sumo_cologne1_ppo.gif" width="380" alt="PPO on cologne1"/> |
| 4-phase symmetric cross intersection (`Discrete(4)`, `Box(21,)`) | Real-world Cologne rush-hour intersection (`Discrete(4)`, `Box(21,)`) |

---

## Installation

Install XuanCe with the optional `sumo` extra (which installs both `sumo-rl` and `eclipse-sumo`), or install them directly in an existing XuanCe environment:

```bash
pip install "xuance[sumo]"
# or, in an existing XuanCe environment:
pip install eclipse-sumo sumo-rl
```

> [!NOTE]
> When `eclipse-sumo` is installed via pip, XuanCe automatically resolves `SUMO_HOME` from `sumo.SUMO_HOME` (or a system `sumo` binary on `PATH` if you use a standalone SUMO installation).

---

## Built-in Single-Intersection Scenarios (`--scenario` / `env_id`)

| Preset (`env_id`) | Description | Observation Space | Action Space | Default `begin_time` |
| :--- | :--- | :---: | :---: | :---: |
| `2way-single-intersection` | 2-way 4-approach single intersection (`single-intersection-vhvh.rou.xml`) | `Box(21,)` | `Discrete(4)` | `0` |
| `single-intersection` | Classic 2-phase single intersection | `Box(11,)` | `Discrete(2)` | `0` |
| `cologne1` | RESCO Cologne single intersection (rush-hour demand) | `Box(21,)` | `Discrete(4)` | `25200` |
| `ingolstadt1` | RESCO Ingolstadt single intersection (rush-hour demand) | `Box(18,)` | `Discrete(3)` | `57600` |

You can also pass your own SUMO network and route files via `net_file` and `route_file` (in Python config / `parser_args` or `--net-file` / `--route-file` in `sumo_demo.py`).

---

## Supported Single-Agent Algorithms & Built-in Configs

| Algorithm (`--algo`) | Policy | Vectorizer | Config File |
| :--- | :--- | :--- | :--- |
| `dqn` | `Basic_Q_network` | `DummyVecEnv` | [`xuance/configs/dqn/sumo.yaml`](../../xuance/configs/dqn/sumo.yaml) |
| `ddqn` | `Basic_Q_network` | `DummyVecEnv` | [`xuance/configs/ddqn/sumo.yaml`](../../xuance/configs/ddqn/sumo.yaml) |
| `dueldqn` | `Duel_Q_network` | `DummyVecEnv` | [`xuance/configs/dueldqn/sumo.yaml`](../../xuance/configs/dueldqn/sumo.yaml) |
| `ppo` | `Categorical_AC` | `DummyVecEnv` | [`xuance/configs/ppo/sumo.yaml`](../../xuance/configs/ppo/sumo.yaml) |
| `a2c` | `Categorical_AC` | `DummyVecEnv` | [`xuance/configs/a2c/sumo.yaml`](../../xuance/configs/a2c/sumo.yaml) |

---

## Quick Start

### 1. Using XuanCe `get_runner` in Python

```python
from argparse import Namespace
from xuance import get_runner

runner = get_runner(
    algo="dqn",
    env="sumo",
    env_id="2way-single-intersection",
    parser_args=Namespace(
        device="cpu",
        parallels=2,
        num_seconds=3600,
        delta_time=5,
        running_steps=20000,
    ),
)
runner.run(mode="benchmark")
```

### 2. Using the Demo CLI (`examples/SUMO/sumo_demo.py`)

Run from the repository root (`xuance/`):

```bash
# Train DQN on 2way-single-intersection, print traffic KPIs, and export dashboard GIF
python examples/SUMO/sumo_demo.py \
  --algo dqn \
  --scenario 2way-single-intersection \
  --num-seconds 600 \
  --running-steps 2000 \
  --eval-interval 1000 \
  --eval-kpis \
  --save-gif results/sumo_dqn.gif

# Train PPO on RESCO cologne1
python examples/SUMO/sumo_demo.py \
  --algo ppo \
  --scenario cologne1 \
  --num-seconds 1200 \
  --running-steps 4000 \
  --eval-kpis

# Run with custom SUMO network & route files
python examples/SUMO/sumo_demo.py \
  --algo dqn \
  --net-file /path/to/network.net.xml \
  --route-file /path/to/routes.rou.xml \
  --eval-kpis
```
