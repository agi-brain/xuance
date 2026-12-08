import argparse
import inspect
import os
from copy import deepcopy
from typing import Dict, Optional

import imageio
import numpy as np
import torch

from xuance import get_runner
from xuance.environment import make_envs

SUPPORTED_ALGOS = ("dqn", "ddqn", "dueldqn", "ppo", "a2c")
ON_POLICY_ALGOS = ("ppo", "a2c")


def parse_args():
    parser = argparse.ArgumentParser(
        description="XuanCe x SUMO: Single-Agent Traffic Signal Control Demo (DRL)"
    )
    parser.add_argument(
        "--algo",
        type=str,
        default="dqn",
        choices=SUPPORTED_ALGOS,
        help="Single-agent DRL algorithm to run (default: dqn).",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="2way-single-intersection",
        help=(
            "Built-in sumo-rl single-intersection preset: "
            "2way-single-intersection, single-intersection, cologne1, ingolstadt1."
        ),
    )
    parser.add_argument("--net-file", type=str, default=None, help="Optional custom SUMO .net.xml path.")
    parser.add_argument("--route-file", type=str, default=None, help="Optional custom SUMO .rou.xml path.")
    parser.add_argument(
        "--reward-fn",
        type=str,
        default="diff-waiting-time",
        help="sumo-rl reward function name (e.g., diff-waiting-time, average-speed, queue, pressure).",
    )
    parser.add_argument("--num-seconds", type=int, default=3600, help="Simulated SUMO seconds per episode.")
    parser.add_argument("--delta-time", type=int, default=5, help="Simulated seconds between RL actions.")
    parser.add_argument("--use-gui", action="store_true", help="Launch sumo-gui instead of headless sumo.")
    parser.add_argument(
        "--mode",
        type=str,
        default="benchmark",
        choices=("train", "test", "benchmark"),
        help="Runner execution mode (default: benchmark).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Neural network training device.",
    )
    parser.add_argument("--parallels", type=int, default=2, help="Number of parallel SUMO environments.")
    parser.add_argument("--running-steps", type=int, default=20000, help="Total environment steps to train.")
    parser.add_argument("--eval-interval", type=int, default=5000, help="Evaluation interval during benchmark.")
    parser.add_argument("--test-episode", type=int, default=1, help="Number of episodes per evaluation.")
    parser.add_argument("--seed", type=int, default=1, help="Random seed.")
    parser.add_argument(
        "--eval-kpis",
        action="store_true",
        help="Run a deterministic evaluation rollout after training and print traffic KPIs.",
    )
    parser.add_argument(
        "--save-gif",
        type=str,
        default=None,
        help="Optional path to save a deterministic evaluation dashboard GIF.",
    )
    return parser.parse_args()


def build_parser_overrides(args: argparse.Namespace) -> argparse.Namespace:
    """Build clean override Namespace without injecting None keys into XuanCe configs."""
    overrides = argparse.Namespace(
        device=args.device,
        parallels=args.parallels,
        num_seconds=args.num_seconds,
        delta_time=args.delta_time,
        reward_fn=args.reward_fn,
        use_gui=args.use_gui,
        running_steps=args.running_steps,
        eval_interval=args.eval_interval,
        test_episode=args.test_episode,
        seed=args.seed,
        env_seed=args.seed,
        render=False,
    )
    if args.net_file:
        overrides.net_file = args.net_file
    if args.route_file:
        overrides.route_file = args.route_file

    if args.algo in ON_POLICY_ALGOS:
        target_horizon = min(256, max(8, args.running_steps // max(1, args.parallels * 2)))
        overrides.horizon_size = target_horizon
    else:
        if args.running_steps < 1000:
            overrides.start_training = max(8, min(64, args.running_steps // 4))
            overrides.batch_size = min(32, overrides.start_training)
            overrides.buffer_size = max(256, args.running_steps * 2)

    return overrides


def _select_eval_action(agent, obs):
    """Call ``agent.get_actions`` for single-agent DRL respecting each algorithm's signature."""
    if hasattr(agent, "_process_observation") and getattr(agent, "use_obsnorm", False):
        obs = agent._process_observation(obs)

    sig_params = inspect.signature(agent.get_actions).parameters
    kwargs = {}
    if "observations" in sig_params:
        kwargs["observations"] = obs
    else:
        first_param = next(iter(sig_params.keys()))
        kwargs[first_param] = obs
    if "test_mode" in sig_params:
        kwargs["test_mode"] = True
    if "deterministic" in sig_params:
        kwargs["deterministic"] = True
    return agent.get_actions(**kwargs).env_actions


def evaluate_and_render(
    runner,
    print_kpis: bool = True,
    gif_path: Optional[str] = None,
    fps: int = 10,
) -> Dict[str, float]:
    """Run one deterministic evaluation episode, printing traffic KPIs and/or exporting a dashboard GIF."""
    eval_config = deepcopy(runner.config)
    eval_config.parallels = 1
    eval_config.vectorize = "DummyVecEnv"
    eval_config.evaluate_on_done = True
    eval_config.use_gui = False
    eval_config.render = bool(gif_path)
    eval_config.render_mode = "rgb_array"

    eval_envs = make_envs(eval_config)
    frames = []
    episode_reward = 0.0
    kpis: Dict[str, float] = {}
    try:
        obs, _ = eval_envs.reset()
        if gif_path:
            frame = eval_envs.render("rgb_array")[0]
            if frame is not None:
                frames.append(np.asarray(frame, dtype=np.uint8))

        done = False
        while not done:
            actions = _select_eval_action(runner.agent, obs)
            obs, rewards, terminated, truncated, infos = eval_envs.step(actions)
            episode_reward += float(rewards[0])
            done = bool(terminated[0]) or bool(truncated[0])

            if done and isinstance(infos[0], dict) and "kpis" in infos[0]:
                kpis = dict(infos[0]["kpis"])

            if gif_path and not done:
                frame = eval_envs.render("rgb_array")[0]
                if frame is not None:
                    frames.append(np.asarray(frame, dtype=np.uint8))
    finally:
        eval_envs.close()

    if print_kpis:
        print(f"\n=== SUMO Traffic Signal Evaluation (return={episode_reward:.3f}) ===")
        if kpis:
            for k, v in sorted(kpis.items()):
                print(f"  {k:<30s} : {v:.4f}")
        else:
            print("  No traffic KPIs returned by environment.")

    if gif_path:
        if frames:
            out_dir = os.path.dirname(os.path.abspath(gif_path))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            imageio.mimsave(gif_path, frames, fps=fps, loop=0)
            print(f"Saved rollout GIF ({len(frames)} frames) to: {gif_path}")
        else:
            print("Warning: SUMO render('rgb_array') produced no frames; skipping GIF export.")

    return kpis


if __name__ == "__main__":
    cli_args = parse_args()
    runner = get_runner(
        algo=cli_args.algo,
        env="sumo",
        env_id=cli_args.scenario,
        parser_args=build_parser_overrides(cli_args),
    )
    runner.run(mode=cli_args.mode)

    if cli_args.eval_kpis or cli_args.save_gif:
        evaluate_and_render(
            runner,
            print_kpis=cli_args.eval_kpis,
            gif_path=cli_args.save_gif,
        )
