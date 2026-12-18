import argparse
import gymnasium as gym


def launch_simulation(config):
    """Initialize the simulation runtime."""
    ...


def load_task_config(config: argparse.Namespace):
    """Load and configure the Isaac Lab task."""
    ...


def make_isaaclab_env(config: argparse.Namespace):
    """Create a vectorized Isaac Lab environment."""
    from isaaclab.app import launch_simulation, add_launcher_args
    import isaaclab_tasks
    from isaaclab_tasks.utils import parse_env_cfg

    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    args_cli = parser.parse_args(["--viz", "newton_gl" if config.render is True else "none"])

    env_cfg = parse_env_cfg(
        task_name=config.env_id,
        device=config.device,
        num_envs=config.parallels,
        overrides=["physics=newton_mjwarp"],
    )

    with launch_simulation(env_cfg, args_cli):
        # 4. 创建环境
        env = gym.make(config.env_id, cfg=env_cfg)
        return env


def close_simulation():
    """Release the simulation runtime."""
    ...