from __future__ import annotations
import os
import json
import time
import csv
import gymnasium as gym
import numpy as np
from copy import deepcopy
from typing import Optional
from argparse import Namespace
from datetime import datetime
from xuance.common.common_tools import create_directory
from xuance.environment import DummyVecEnv, SubprocVecEnv, make_envs
from xuance.engine import RunnerBase


class RunnerDRL(RunnerBase):
    """Runner for single-agent Deep Reinforcement Learning (DRL).

    RunnerDRL orchestrates the full lifecycle of an experiment, including
    environment creation, agent initialization, training, testing, and
    benchmarking. It is responsible for experiment-level logic rather than
    algorithmic details.

    Responsibilities:
        - Create and manage environments and agent (unless injected externally).
        - Control training, testing, and benchmarking workflows.
        - Handle experiment-level logic (run mode, evaluation loop, model saving).
        - Manage resource lifecycle (envs.close(), agent.finish()) based on
          ownership semantics.

    Notes:
        - Algorithm-specific logic should remain inside the Agent.
        - Runner focuses on experiment orchestration and reproducibility.
    """
    def __init__(self,
                 config: Namespace,
                 envs: Optional[DummyVecEnv | SubprocVecEnv] = None,
                 agent=None,
                 manage_resources: bool = None):
        """Initialize the DRL runner.

        This constructor sets up the experiment context. By default, the runner
        creates environments and agent internally using the provided configuration.
        Advanced users may inject pre-created environments or agents.

        Resource ownership is determined automatically unless explicitly specified
        via `manage_resources`.

        Args:
           config: Experiment configuration object. It contains environment,
               agent, and runtime settings.
           envs (optional): Pre-created environments. If None, environments will
               be created internally by the runner.
           agent (optional): Pre-created agent. If None, the runner will build
               the agent using the registry.
           manage_resources (optional): Whether the runner is responsible for
               closing environments and finalizing the agent.
               - If None, ownership is inferred automatically.
               - If True, runner will call envs.close() and agent.finish().
               - If False, resource lifecycle is managed externally.
        """
        # Store configuration
        self.config = config
        self.env_id = self.config.env_id

        super(RunnerDRL, self).__init__(self.config, envs, agent, manage_resources)

        if self.env_id in ['Platform-v0']:
            self.config.observation_space = self.envs.observation_space.spaces[0]
            old_as = self.envs.action_space
            num_disact = old_as.spaces[0].n
            self.config.action_space = gym.spaces.Tuple(
                (old_as.spaces[0], *(gym.spaces.Box(old_as.spaces[1].spaces[i].low,
                                                    old_as.spaces[1].spaces[i].high, dtype=np.float32) for i in
                                     range(0, num_disact))))
        else:
            self.config.observation_space = self.envs.observation_space
            self.config.action_space = self.envs.action_space

        # Build agent if not injected externally
        dl_toolbox = getattr(self.config, "dl_toolbox", "torch").lower()
        if dl_toolbox == "torch":
            from xuance.torch.agents import REGISTRY_Agents
            from xuance.torch.utils import collect_device_info
        elif dl_toolbox == "tensorflow":
            from xuance.tensorflow.agents import REGISTRY_Agents
            from xuance.tensorflow.utils import collect_device_info
        elif dl_toolbox == "mindspore":
            from xuance.mindspore.agents import REGISTRY_Agents
            from xuance.mindspore.utils import collect_device_info
        else:
            raise ValueError(f"Unsupported dl_toolbox: {dl_toolbox}")
        self.collect_device_info = collect_device_info
        self.agent = REGISTRY_Agents[self.config.agent](self.config, self.envs) if agent is None else agent

        # Distributed training setup (rank-aware behavior)
        if self.agent.distributed_training:
            self.rank = int(os.environ['RANK'])

    def _ensure_checkpoint_support(self):
        if not (hasattr(self.agent, "save_checkpoint") and hasattr(self.agent, "load_checkpoint")):
            raise NotImplementedError(
                f"Checkpoint/resume is currently only supported for single-agent PyTorch agents "
                f"(got {type(self.agent).__name__})."
            )

    @staticmethod
    def _prepare_single_csv(csv_path: str, header: list, resume_step: Optional[int] = None) -> None:
        if resume_step is not None and os.path.isfile(csv_path):
            kept_rows = []
            with open(csv_path, "r", newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                existing_header = next(reader, None)
                for row in reader:
                    if not row:
                        continue
                    try:
                        row_step = int(float(row[0]))
                    except (ValueError, IndexError):
                        continue
                    if row_step <= resume_step:
                        kept_rows.append(row)
            out_header = existing_header if existing_header else header
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(out_header)
                writer.writerows(kept_rows)
            return

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)

    def _prepare_benchmark_csvs(self,
                                test_scores_csv: str,
                                learning_curve_csv: str,
                                test_episodes: int,
                                resume_step: Optional[int] = None) -> None:
        scores_header = ["step"] + [f"return_episode_{i}" for i in range(test_episodes)]
        curve_header = ["step", "avg_return"]
        self._prepare_single_csv(test_scores_csv, scores_header, resume_step=resume_step)
        self._prepare_single_csv(learning_curve_csv, curve_header, resume_step=resume_step)

    def _run_train(self, **kwargs):
        running_steps = kwargs.get('running_steps', self.config.running_steps)
        resume_from = kwargs.get('resume_from', getattr(self.config, 'resume_from', None))
        checkpoint_interval = kwargs.get('checkpoint_interval', getattr(self.config, 'checkpoint_interval', None))
        checkpoint_dir = kwargs.get('checkpoint_dir', getattr(self.config, 'checkpoint_dir', None))
        save_buffer = kwargs.get('save_buffer', getattr(self.config, 'save_buffer', False))
        load_buffer = kwargs.get('load_buffer', getattr(self.config, 'load_buffer', None))
        save_checkpoint = kwargs.get('save_checkpoint', getattr(self.config, 'save_checkpoint', False))

        if save_checkpoint or (checkpoint_interval is not None and int(checkpoint_interval) > 0):
            self._ensure_checkpoint_support()

        if resume_from:
            self._ensure_checkpoint_support()
            self.agent.load_checkpoint(resume_from, load_buffer=load_buffer)
            remaining_env_steps = max(0, int(running_steps) - int(self.agent.current_step))
        else:
            remaining_env_steps = int(running_steps)

        n_train_steps = max(1, remaining_env_steps // self.n_envs) if remaining_env_steps > 0 else 0
        if checkpoint_interval is not None and int(checkpoint_interval) > 0 and n_train_steps > 0:
            chunk_steps = max(1, int(checkpoint_interval) // self.n_envs)
            steps_left = n_train_steps
            while steps_left > 0:
                cur_chunk = min(chunk_steps, steps_left)
                self.agent.train(cur_chunk)
                steps_left -= cur_chunk
                self.agent.save_checkpoint(
                    checkpoint_path=checkpoint_dir,
                    checkpoint_name="latest_checkpoint.pt",
                    save_buffer=save_buffer,
                    extra_state={"mode": "train", "running_steps": int(running_steps)},
                )
        elif n_train_steps > 0:
            self.agent.train(n_train_steps)

        self.rprint("Finish training.")
        self.agent.save_model(model_name="final_train_model")
        if save_checkpoint or (checkpoint_interval is not None and int(checkpoint_interval) > 0):
            self.agent.save_checkpoint(
                checkpoint_path=checkpoint_dir,
                checkpoint_name="latest_checkpoint.pt",
                save_buffer=save_buffer,
                extra_state={"mode": "train", "running_steps": int(running_steps)},
            )

    def _run_test(self, **kwargs):
        config_test = deepcopy(self.config)
        config_test.parallels = kwargs.get("n_envs", 1)
        config_test.render = kwargs.get('render', True)
        config_test.render_mode = kwargs.get('render_mode', getattr(self.config, 'render_mode', 'human'))
        model_path = kwargs.get('model_path', self.agent.model_dir_load)
        model_name = kwargs.get('model_name', None)
        test_episodes = kwargs.get('test_episodes', self.config.test_episode)
        test_envs = make_envs(config_test)

        if self.rank == 0:
            self.agent.load_model(model_path, model=model_name)
            scores = self.agent.test(test_episodes=test_episodes, test_envs=test_envs, close_envs=True)
            print("\n---------------------Testing Results--------------------")
            print("Test Episode Scores: ", scores)
            print(f"Mean Score: {np.mean(scores)}, Std: {np.std(scores)}")
            print("Best Score: %.2f" % max(scores))
            print("Finish testing.")

    def _run_benchmark(self, **kwargs):
        running_steps = kwargs.get('running_steps', self.config.running_steps)
        raw_eval_interval = kwargs.get('eval_interval', self.config.eval_interval)
        eval_interval = raw_eval_interval
        test_episodes = kwargs.get('test_episodes', self.config.test_episode)
        benchmark_result_path = kwargs.get('benchmark_result_path', self.config.result_dir)
        resume_from = kwargs.get('resume_from', getattr(self.config, 'resume_from', None))
        checkpoint_interval = kwargs.get('checkpoint_interval', getattr(self.config, 'checkpoint_interval', None))
        checkpoint_dir = kwargs.get('checkpoint_dir', getattr(self.config, 'checkpoint_dir', None))
        save_buffer = kwargs.get('save_buffer', getattr(self.config, 'save_buffer', False))
        load_buffer = kwargs.get('load_buffer', getattr(self.config, 'load_buffer', None))
        save_checkpoint = kwargs.get('save_checkpoint', getattr(self.config, 'save_checkpoint', False))

        if save_checkpoint or resume_from or (checkpoint_interval is not None and int(checkpoint_interval) > 0):
            self._ensure_checkpoint_support()

        best_model_path = os.path.join(os.getcwd(), benchmark_result_path, "best_model")
        # Prepare directory for storing benchmark results.
        benchmark_result_path = os.path.join(os.getcwd(), benchmark_result_path)
        create_directory(benchmark_result_path)
        ckpt_dir = checkpoint_dir if checkpoint_dir is not None else os.path.join(benchmark_result_path, "checkpoints")
        # Create test_scores.csv file to store testing scores.
        test_scores_csv = os.path.join(benchmark_result_path, "test_scores.csv")
        learning_curve_csv = os.path.join(benchmark_result_path, "learning_curve.csv")

        train_steps = max(1, running_steps // self.n_envs)
        eval_interval = max(1, eval_interval // self.n_envs)
        num_epoch = train_steps // eval_interval

        start_time = time.time()
        start_time_iso = datetime.now().astimezone().isoformat()
        if resume_from:
            runner_state = self.agent.load_checkpoint(resume_from, load_buffer=load_buffer)
            start_epoch = (
                int(runner_state["next_epoch"])
                if "next_epoch" in runner_state
                else int(self.agent.current_step // max(1, eval_interval * self.n_envs))
            )
            best_scores_info = runner_state.get("best_scores_info") or {
                "mean": -np.inf,
                "std": 0.0,
                "step": int(self.agent.current_step),
            }
            best_model_time_iso = runner_state.get("best_model_time_iso", start_time_iso)
            elapsed_offset = float(runner_state.get("elapsed_seconds", 0.0))
            if self.rank == 0:
                self._prepare_benchmark_csvs(
                    test_scores_csv,
                    learning_curve_csv,
                    test_episodes,
                    resume_step=int(self.agent.current_step),
                )
        else:
            start_epoch = 0
            best_model_time_iso = start_time_iso
            elapsed_offset = 0.0
            if self.rank == 0:
                self._prepare_benchmark_csvs(test_scores_csv, learning_curve_csv, test_episodes, resume_step=None)

        meta_data = self.agent.meta_data
        meta_data['benchmark'] = {
            "running_steps": running_steps,
            "eval_interval": raw_eval_interval,
            "test_episodes": test_episodes,
        }
        meta_data["system_info"] = self.collect_device_info(rank=int(getattr(self, "rank", 0)), agent=self.agent)
        config_dict = vars(self.agent.config).copy()
        config_dict.pop("observation_space", None)
        config_dict.pop("action_space", None)

        # Prepare testing environments.
        config_test = deepcopy(self.config)
        config_test.parallels = test_episodes
        test_envs = make_envs(config_test)

        # Start benchmarking...
        if not resume_from:
            if self.rank == 0:
                test_scores = self.agent.test(test_episodes=test_episodes, test_envs=test_envs, close_envs=False)
                with open(test_scores_csv, "a", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow([int(self.agent.current_step)] + test_scores)
                with open(learning_curve_csv, "a", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow([int(self.agent.current_step), np.mean(test_scores)])
            else:
                test_scores = 0.0
            best_scores_info = {"mean": float(np.mean(test_scores)),
                                "std": float(np.std(test_scores)),
                                "step": int(self.agent.current_step)}

        last_ckpt_step = int(self.agent.current_step)
        for i_epoch in range(start_epoch, num_epoch):
            self.rprint("Epoch: %d/%d:" % (i_epoch, num_epoch))
            self.agent.train(train_steps=eval_interval)
            if self.rank == 0:
                test_scores = self.agent.test(test_episodes=test_episodes,
                                              test_envs=test_envs,
                                              close_envs=False)
                with open(test_scores_csv, "a", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow([int(self.agent.current_step)] + test_scores)
                with open(learning_curve_csv, "a", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow([int(self.agent.current_step), np.mean(test_scores)])

                if np.mean(test_scores) > best_scores_info["mean"]:
                    best_scores_info = {"mean": float(np.mean(test_scores)),
                                        "std": float(np.std(test_scores)),
                                        "step": int(self.agent.current_step)}
                    # save best model
                    self.agent.save_model(model_name="best_model", model_path=best_model_path)
                    best_model_time_iso = datetime.now().astimezone().isoformat()

            should_save_ckpt = False
            if checkpoint_interval is not None and int(checkpoint_interval) > 0:
                if (int(self.agent.current_step) - last_ckpt_step) >= int(checkpoint_interval) or (i_epoch + 1 == num_epoch):
                    should_save_ckpt = True
            elif save_checkpoint or resume_from:
                should_save_ckpt = True

            if should_save_ckpt:
                self.agent.save_checkpoint(
                    checkpoint_path=ckpt_dir,
                    checkpoint_name="latest_checkpoint.pt",
                    save_buffer=save_buffer,
                    extra_state={
                        "mode": "benchmark",
                        "next_epoch": i_epoch + 1,
                        "best_scores_info": best_scores_info,
                        "best_model_time_iso": best_model_time_iso,
                        "elapsed_seconds": round(elapsed_offset + (time.time() - start_time), 3),
                    },
                )
                last_ckpt_step = int(self.agent.current_step)

        # End benchmarking.
        # Save best model information.
        end_time = time.time()
        end_time_iso = datetime.now().astimezone().isoformat()
        timestamps = {
            "start_time": start_time_iso,
            "best_model_time": best_model_time_iso,
            "end_time": end_time_iso,
            "elapsed_seconds": round(elapsed_offset + (end_time - start_time), 3)
        }
        meta_data["timestamps"] = timestamps
        if self.rank == 0:
            with open(os.path.join(benchmark_result_path, "meta_data.json"), "w", encoding='utf-8') as f:
                json.dump(meta_data, f, indent=2, ensure_ascii=False)
            with open(os.path.join(benchmark_result_path, "config.json"), "w", encoding='utf-8') as f:
                json.dump(config_dict, f, indent=2, ensure_ascii=False)
            with open(os.path.join(benchmark_result_path, "best_model_info.json"), "w", encoding='utf-8') as f:
                json.dump(best_scores_info, f, indent=2, ensure_ascii=False)

        self.agent.save_model(model_name="final_train_model.pth")
        test_envs.close()
        self.rprint("Best Model Score: %.2f, std=%.2f. "
                    "Best Step: %d" % (best_scores_info["mean"], best_scores_info["std"],
                                       best_scores_info["step"]))

